# Support-code LoRA recipe

A real CPU LoRA experiment for a synthetic support-queue classification task. It is deliberately separate from the dependency-free Node tests: those tests use a deterministic fake trainer, while [`train_peft_lora.py`](train_peft_lora.py) loads a local causal LM, computes cross-entropy on assistant tokens only, backpropagates, updates LoRA parameters with AdamW, saves a PEFT adapter, and evaluates it.

## Data

- Source: [`generate_dataset.mjs`](generate_dataset.mjs), deterministic synthetic English messages.
- License: MIT for this generated dataset; it contains no real customer data, emails, credentials, or personal identifiers.
- Task: classify into `billing`, `technical`, `account`, or `other` and return the category plus its learned queue code. The code map is in [`task.json`](task.json), but is intentionally absent from the prompt.
- Split: 64 train / 24 held-out eval records, 16/6 per category. Train and eval use disjoint message templates. Every id and input is unique across both splits.
- Integrity: [`manifest.json`](manifest.json) records record counts and SHA-256/byte counts for the JSONL files. Regenerate with `node generate_dataset.mjs`; rerun the Node test suite after changing templates.

The arbitrary queue-code map prevents a base model from solving the task by ordinary language understanding. Success therefore measures whether the adapter learned the mapping and can apply it to unseen message templates. It is a specialization smoke test, not a production support classifier.

## Train and evaluate

Tested with Python 3.12.14, PyTorch 2.9.1+cpu, Transformers 5.27.1, PEFT 0.22.0, and Accelerate 1.16.0. Install those packages from a reachable package index and keep the base model checkpoint (`Qwen/Qwen2.5-0.5B-Instruct`, Apache-2.0) in a local directory.

```sh
python train_peft_lora.py \
  --model-dir <local Qwen2.5-0.5B-Instruct directory> \
  --task-dir . \
  --output-dir <ignored workspace>/.smf/training/support-code-peft/adapter \
  --threads 4 --epochs 3 --max-length 128 \
  --layers-to-transform 23
```

`--layers-to-transform` is zero-based and optional; the recorded run targets only the last Qwen2.5-0.5B transformer layer to keep CPU backward cost practical. `--gradient-checkpointing` is opt-in. The output directory receives the PEFT adapter files; the parent receives `training_summary.json` and `eval_details.json` with the prompt-only baseline (`disable_adapter`) and adapted target results. The script writes local absolute paths in the raw summary; publish only a sanitized evidence copy.

An existing adapter can be continued into a new output directory with `--resume-adapter <adapter-directory>`. In that mode, `--epochs` counts additional epochs and the saved LoRA topology (rank, alpha, dropout, modules, layers) is read from the adapter config rather than from CLI defaults. Keep the first run's directory intact when comparing a continuation so negative and subsequent results remain auditable.

Do not commit weights. A published adapter release would need its own base/data license review, exact-file data audit, adapter digest, and held-out evaluation; this recipe's synthetic data makes it a reasonable low-risk candidate, but publishing the weights is not required to publish the recipe or the evidence.
