#!/usr/bin/env python
"""Real CPU LoRA training/evaluation for the synthetic support-code task.

This is an actual gradient-update trainer using PyTorch, Transformers and PEFT.
It is intentionally separate from the fake trainer used by dependency-free unit tests.
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import random
import time
from pathlib import Path

import torch
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_TASK_DIR = Path(__file__).resolve().parent


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", required=True, help="Local directory containing Qwen2.5-0.5B-Instruct (config, tokenizer, safetensors).")
    parser.add_argument("--task-dir", default=str(DEFAULT_TASK_DIR))
    parser.add_argument("--output-dir", default=str(REPO_ROOT / ".smf" / "training" / "support-code-peft" / "adapter"))
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--rank", type=int, default=8)
    parser.add_argument("--alpha", type=int, default=16)
    parser.add_argument("--dropout", type=float, default=0.05)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--max-length", type=int, default=192)
    parser.add_argument("--max-new-tokens", type=int, default=32)
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--target-modules", default="q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj")
    parser.add_argument(
        "--layers-to-transform", default="",
        help="Optional comma-separated zero-based transformer layer indexes for LoRA; empty targets every layer.",
    )
    parser.add_argument(
        "--gradient-checkpointing", action="store_true",
        help="Trade compute for memory; off by default, useful when adapting all layers on a small host.",
    )
    parser.add_argument(
        "--resume-adapter", default="",
        help="Optional existing PEFT adapter directory; train it further into --output-dir.",
    )
    parser.add_argument("--limit-train", type=int, default=0, help="Debug only; 0 uses the complete train file.")
    return parser.parse_args()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_jsonl(path: Path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def encode_example(example, tokenizer, system: str, max_length: int):
    assistant = json.dumps(example["output"], ensure_ascii=False, separators=(",", ":"))
    prompt_messages = [{"role": "system", "content": system}, {"role": "user", "content": example["input"]}]
    full_messages = prompt_messages + [{"role": "assistant", "content": assistant}]
    prompt_text = tokenizer.apply_chat_template(prompt_messages, tokenize=False, add_generation_prompt=True)
    full_text = tokenizer.apply_chat_template(full_messages, tokenize=False, add_generation_prompt=False)
    if not full_text.startswith(prompt_text):
        raise RuntimeError("chat template did not produce a stable assistant prefix")
    prompt_ids = tokenizer(prompt_text, add_special_tokens=False)["input_ids"]
    full_ids = tokenizer(full_text, add_special_tokens=False)["input_ids"]
    if full_ids[: len(prompt_ids)] != prompt_ids:
        raise RuntimeError("prompt token sequence is not a prefix of the full token sequence")
    full_ids = full_ids[:max_length]
    labels = [-100] * len(prompt_ids) + full_ids[len(prompt_ids):]
    labels = labels[:max_length]
    return {
        "input_ids": torch.tensor(full_ids, dtype=torch.long),
        "labels": torch.tensor(labels, dtype=torch.long),
        "attention_mask": torch.ones(len(full_ids), dtype=torch.long),
    }


def collate(batch, pad_id: int):
    width = max(len(item["input_ids"]) for item in batch)
    ids, labels, masks = [], [], []
    for item in batch:
        pad = width - len(item["input_ids"])
        ids.append(torch.cat([item["input_ids"], torch.full((pad,), pad_id, dtype=torch.long)]))
        labels.append(torch.cat([item["labels"], torch.full((pad,), -100, dtype=torch.long)]))
        masks.append(torch.cat([item["attention_mask"], torch.zeros(pad, dtype=torch.long)]))
    return {"input_ids": torch.stack(ids), "labels": torch.stack(labels), "attention_mask": torch.stack(masks)}


def extract_json(text: str):
    clean = text.split("<|im_end|>")[0].strip()
    try:
        return json.loads(clean), True
    except Exception:
        pass
    start, end = clean.find("{"), clean.rfind("}")
    if start >= 0 and end > start:
        try:
            return json.loads(clean[start : end + 1]), False
        except Exception:
            pass
    return None, False


def generate_batch(model, tokenizer, system: str, inputs: list[str], max_new_tokens: int):
    prompts = [
        tokenizer.apply_chat_template(
            [{"role": "system", "content": system}, {"role": "user", "content": text}],
            tokenize=False,
            add_generation_prompt=True,
        )
        for text in inputs
    ]
    encoded = tokenizer(prompts, return_tensors="pt", padding=True, add_special_tokens=False)
    with torch.inference_mode():
        generated = model.generate(
            **encoded,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
    new_tokens = generated[:, encoded["input_ids"].shape[1] :]
    return tokenizer.batch_decode(new_tokens, skip_special_tokens=True)


def evaluate(model, tokenizer, system: str, rows, batch_size: int, max_new_tokens: int):
    output = {}
    for mode in ("prompt", "target"):
        details = []
        strict_valid = 0
        correct = 0
        ctx = model.disable_adapter() if mode == "prompt" else contextlib.nullcontext()
        with ctx:
            for start in range(0, len(rows), batch_size):
                batch = rows[start : start + batch_size]
                texts = generate_batch(model, tokenizer, system, [row["input"] for row in batch], max_new_tokens)
                for row, text in zip(batch, texts):
                    parsed, strict = extract_json(text)
                    is_correct = parsed == row["output"]
                    strict_valid += int(strict)
                    correct += int(is_correct)
                    details.append({
                        "id": row["id"],
                        "expected": row["output"],
                        "content": text.strip(),
                        "parsed": parsed,
                        "strict_json": strict,
                        "correct": is_correct,
                    })
        output[mode] = {
            "total": len(rows),
            "strict_json_valid": strict_valid,
            "correct": correct,
            "accuracy": correct / len(rows) if rows else None,
            "details": details,
        }
    return output


def main():
    args = parse_args()
    torch.set_num_threads(args.threads)
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    task_dir = Path(args.task_dir).resolve()
    model_dir = Path(args.model_dir).resolve()
    output_dir = Path(args.output_dir).resolve()
    resumed_adapter = Path(args.resume_adapter).resolve() if args.resume_adapter else None
    if resumed_adapter and not (resumed_adapter / "adapter_config.json").is_file():
        raise FileNotFoundError(f"Resume adapter has no adapter_config.json: {resumed_adapter}")
    output_dir.mkdir(parents=True, exist_ok=True)
    task = json.loads((task_dir / "task.json").read_text(encoding="utf-8"))
    train_rows = read_jsonl(task_dir / "train.jsonl")
    eval_rows = read_jsonl(task_dir / "eval.jsonl")
    if args.limit_train:
        train_rows = train_rows[: args.limit_train]
    print(json.dumps({
        "event": "start", "task": task["id"], "model": task["model"],
        "train": len(train_rows), "eval": len(eval_rows), "torch": torch.__version__,
        "epochs": args.epochs, "rank": args.rank, "alpha": args.alpha,
        "batch_size": args.batch_size, "grad_accum": args.grad_accum,
        "threads": args.threads, "cuda": torch.cuda.is_available(),
        "layers_to_transform": "from-resume-adapter" if resumed_adapter else (args.layers_to_transform or "all"),
        "gradient_checkpointing": args.gradient_checkpointing,
        "resume_adapter": str(resumed_adapter) if resumed_adapter else None,
    }), flush=True)

    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    model = AutoModelForCausalLM.from_pretrained(
        model_dir, dtype=torch.float32, low_cpu_mem_usage=True, local_files_only=True,
    )
    model.config.use_cache = False
    if args.gradient_checkpointing and hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()
    if resumed_adapter:
        model = PeftModel.from_pretrained(model, str(resumed_adapter), is_trainable=True)
        peft_config = model.peft_config[model.active_adapter]
        target_modules = sorted(peft_config.target_modules) if not isinstance(peft_config.target_modules, str) else [peft_config.target_modules]
        raw_layers = peft_config.layers_to_transform
        if raw_layers is None:
            layers_to_transform = None
        elif isinstance(raw_layers, int):
            layers_to_transform = [raw_layers]
        else:
            layers_to_transform = [int(value) for value in raw_layers]
        active_rank = peft_config.r
        active_alpha = peft_config.lora_alpha
        active_dropout = peft_config.lora_dropout
    else:
        target_modules = [name.strip() for name in args.target_modules.split(",") if name.strip()]
        layers_to_transform = (
            [int(value.strip()) for value in args.layers_to_transform.split(",") if value.strip()]
            if args.layers_to_transform.strip() else None
        )
        lora = LoraConfig(
            r=args.rank, lora_alpha=args.alpha, lora_dropout=args.dropout,
            bias="none", task_type="CAUSAL_LM", target_modules=target_modules,
            layers_to_transform=layers_to_transform,
        )
        model = get_peft_model(model, lora)
        active_rank = args.rank
        active_alpha = args.alpha
        active_dropout = args.dropout
    trainable = sum(param.numel() for param in model.parameters() if param.requires_grad)
    total = sum(param.numel() for param in model.parameters())
    print(json.dumps({"event": "model_ready", "trainable": trainable, "total": total, "fraction": trainable / total}), flush=True)

    encoded_train = [encode_example(row, tokenizer, task["system"], args.max_length) for row in train_rows]
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=0.01)
    optimizer_steps_per_epoch = max(1, (len(encoded_train) + args.batch_size - 1) // args.batch_size)
    total_optimizer_steps = args.epochs * ((optimizer_steps_per_epoch + args.grad_accum - 1) // args.grad_accum)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, total_optimizer_steps))
    model.train()
    started = time.time()
    losses = []
    optimizer_step = 0
    for epoch in range(args.epochs):
        order = list(range(len(encoded_train)))
        random.Random(args.seed + epoch).shuffle(order)
        epoch_losses = []
        optimizer.zero_grad(set_to_none=True)
        for batch_start in range(0, len(order), args.batch_size):
            indexes = order[batch_start : batch_start + args.batch_size]
            batch = collate([encoded_train[i] for i in indexes], tokenizer.pad_token_id)
            loss = model(**batch).loss
            if not torch.isfinite(loss):
                raise RuntimeError(f"non-finite loss at epoch {epoch + 1}")
            (loss / args.grad_accum).backward()
            epoch_losses.append(float(loss.detach()))
            losses.append(float(loss.detach()))
            should_step = ((batch_start // args.batch_size) + 1) % args.grad_accum == 0 or batch_start + args.batch_size >= len(order)
            if should_step:
                torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                optimizer_step += 1
                print(json.dumps({
                    "event": "optimizer_step", "optimizer_step": optimizer_step, "epoch": epoch + 1,
                    "loss": round(float(loss.detach()), 6), "elapsed_s": round(time.time() - started, 2),
                }), flush=True)
        print(json.dumps({
            "event": "epoch_end", "epoch": epoch + 1, "mean_loss": sum(epoch_losses) / len(epoch_losses),
            "elapsed_s": round(time.time() - started, 2),
        }), flush=True)
    train_elapsed = time.time() - started
    model.save_pretrained(output_dir)
    print(json.dumps({"event": "adapter_saved", "output_dir": str(output_dir), "elapsed_s": round(train_elapsed, 2)}), flush=True)

    model.config.use_cache = True
    tokenizer.padding_side = "left"
    model.eval()
    evaluation = evaluate(model, tokenizer, task["system"], eval_rows, max(1, args.batch_size), args.max_new_tokens)
    for mode in ("prompt", "target"):
        print(json.dumps({
            "event": "eval", "mode": mode, "correct": evaluation[mode]["correct"],
            "total": evaluation[mode]["total"], "strict_json_valid": evaluation[mode]["strict_json_valid"],
        }), flush=True)

    adapter_files = {name: sha256_file(output_dir / name) for name in ("adapter_model.safetensors", "adapter_config.json")}
    summary = {
        "schema": "smf.peft-training-result.v1",
        "taskId": task["id"],
        "taskSha256": sha256_file(task_dir / "task.json"),
        "trainFileSha256": sha256_file(task_dir / "train.jsonl"),
        "evalFileSha256": sha256_file(task_dir / "eval.jsonl"),
        "baseModel": {"name": task["model"], "weightsSha256": sha256_file(model_dir / "model.safetensors")},
        "versions": {
            "python": __import__("sys").version.split()[0],
            "torch": torch.__version__,
            "transformers": __import__("transformers").__version__,
            "peft": __import__("peft").__version__,
        },
        "hyperparameters": {
            "epochs": args.epochs, "learningRate": args.lr, "rank": active_rank, "alpha": active_alpha,
            "dropout": active_dropout, "batchSize": args.batch_size, "gradientAccumulation": args.grad_accum,
            "maxLength": args.max_length, "seed": args.seed, "threads": args.threads,
            "targetModules": target_modules,
            "layersToTransform": layers_to_transform if layers_to_transform is not None else "all",
            "gradientCheckpointing": args.gradient_checkpointing,
            "precision": "float32", "device": "cpu",
        },
        "counts": {"train": len(train_rows), "eval": len(eval_rows), "optimizerSteps": optimizer_step, "trainableParameters": trainable, "totalParameters": total},
        "training": {
            "elapsedSeconds": round(train_elapsed, 3), "meanLossLastEpoch": sum(losses[-max(1, len(losses) // args.epochs):]) / max(1, len(losses) // args.epochs),
            "lossFirst": losses[0], "lossLast": losses[-1],
        },
        "adapter": {"directory": str(output_dir), "files": adapter_files},
        "resumedFrom": {
            "enabled": resumed_adapter is not None,
            "files": {
                name: sha256_file(resumed_adapter / name)
                for name in ("adapter_model.safetensors", "adapter_config.json")
            } if resumed_adapter else {},
        },
        "evaluation": {mode: {key: value for key, value in evaluation[mode].items() if key != "details"} for mode in ("prompt", "target")},
    }
    (output_dir.parent / "training_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (output_dir.parent / "eval_details.json").write_text(json.dumps({"schema": "smf.peft-eval-details.v1", "taskId": task["id"], "modes": evaluation}, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"event": "complete", "summary": str(output_dir.parent / "training_summary.json")}), flush=True)


if __name__ == "__main__":
    main()
