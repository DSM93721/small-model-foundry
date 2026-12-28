# Real-model smoke evaluation

This is a small, reproducible smoke test of the calling stack. It is not a benchmark of model quality, does not compare routers, and has no confidence-interval or significance claim.

## Setup

- Date: 2026-12-28 (Asia/Shanghai).
- Host: Windows, 7.8 GB RAM, CPU inference.
- Node.js: v26.15.0.
- Model: `Qwen2.5-0.5B-Instruct-GGUF`, file `qwen2.5-0.5b-instruct-q4_k_m.gguf`, 491,400,032 bytes, SHA-256 `74a4da8c9fdbcd15bd1f6d01d621410d31c6fc00986f5eb687824e7b93d7a9db`.
- Runtime: llama.cpp release `b13368`, Windows x64 CPU archive. Command: `llama-server -m <model.gguf> --host 127.0.0.1 --port 11535 -c 1024 -t 6 --parallel 1`.
- Workspace: [`examples/foundry.json`](../examples/foundry.json), with endpoint overridden to the local server.
- Cases: [`examples/cases.json`](../examples/cases.json), 12 synthetic English tasks across three prompt experts (four per expert).
- Execution: sequential, one pass, no retry, greedy decoding (`temperature: 0`, `top_p: 1`, fixed seed), response schema enabled for the three experts.

Source benchmark file: [`benchmarks/qwen2.5-0.5b-llamacpp-b13368.json`](../benchmarks/qwen2.5-0.5b-llamacpp-b13368.json). Its per-case rows retain generated content, parsed values, token usage, timings, and route/error records. Times and token counts are observations from this one run.

## Modes

- `routed`: production deterministic router followed by the selected expert.
- `base`: generic assistant system prompt on the same base, no specialist instructions and no expert schema requirement.
- `target`: labelled expert called directly, bypassing routing.
- `prompt`: labelled expert's prompt on the base weights, ignoring a LoRA adapter (not run here because all three shipped experts use prompt adapters).

Passing a case means all declared checks in `expect` hold. Checks are JSON subset matches (objects recursively, arrays exactly), exact substring checks, and/or non-empty content. Errors are reported rather than retried.

## Results

<!-- RESULTS_START -->
| Mode | Attempted | Calls completed | Errors | Passed | Pass rate | Routed-label accuracy | Mean elapsed |
|---|---:|---:|---:|---:|---:|---:|---:|
| `routed` | 12 | 11 | 1 (`OUTPUT_SCHEMA_MISMATCH`) | 4 | 4/12 = 33.33% | 12/12 = 100% | 9,447 ms |
| `base` | 12 | 12 | 0 | 0 | 0/12 = 0% | — | 9,818 ms |
| `target` | 12 | 11 | 1 (`OUTPUT_SCHEMA_MISMATCH`) | 4 | 4/12 = 33.33% | — | 8,925 ms |

Routed per expert: ticket triage **1/4** passed (0 errors), invoice extraction **1/4** passed (1 schema error), reply drafting **2/4** passed (0 errors).

| Case | Routed | Base | Target |
|---|---|---|---|
| ticket-01 | FAIL | FAIL | FAIL |
| ticket-02 | PASS | FAIL | PASS |
| ticket-03 | FAIL | FAIL | FAIL |
| ticket-04 | FAIL | FAIL | FAIL |
| invoice-01 | `OUTPUT_SCHEMA_MISMATCH` | FAIL | `OUTPUT_SCHEMA_MISMATCH` |
| invoice-02 | FAIL | FAIL | FAIL |
| invoice-03 | FAIL | FAIL | FAIL |
| invoice-04 | PASS | FAIL | PASS |
| reply-01 | FAIL | FAIL | FAIL |
| reply-02 | PASS | FAIL | PASS |
| reply-03 | FAIL | FAIL | FAIL |
| reply-04 | PASS | FAIL | PASS |

The routed/target token sums omit the invoice-01 call because schema validation raised before usage was attached to the error; the native evaluation file still has `ok:false` and the error code for that row. Those sums are therefore not used as a cost claim.
<!-- RESULTS_END -->

## Reading the result

Routing was exercised end-to-end: every request carried an explicit structured intent, all 12 labels were selected correctly, and no case intentionally requested an ambiguous route. `routed` and `target` produced the same pass/fail/error state for every case, so routing introduced no observed loss on these unambiguous labels.

The specialist prompt plus response contract produced more schema-usable outputs than the generic baseline: 4/12 cases satisfied all expected fields versus 0/12 for `base`. That does not show the 0.5B model is generally good at these tasks. It made the expected field names but often chose the wrong category/urgency, missed invoice total/currency, declared routine replies `needs_human: true`, or failed a numeric field's schema (`total` returned as a string in invoice-01). This is a **weak positive for the calling contract and a clear negative for task accuracy**: 8/12 routed calls did not pass their expected checks (one as a typed error).

This prompt-expert smoke test does **not** establish that a LoRA adapter improves over its prompt-only counterpart. The separate real PEFT experiment below tests prompt-only versus adapted behavior on a different synthetic task with its own data and metrics. Neither evaluation includes human grading, multilingual tasks, adversarial prompt injection, or independent live endpoint baselines.

## Real PEFT LoRA training and held-out evaluation

This experiment asks whether an actual gradient-trained LoRA adapter can learn a task-specific mapping that the base prompt does not supply.

### Setup

- Date: 2026-12-28 (Asia/Shanghai). Host: Windows, 8 GB RAM, 4 physical cores / 8 logical threads, Intel Core i5-9300H, CPU only, float32.
- Base model: `Qwen2.5-0.5B-Instruct` local Hugging Face-style checkpoint; `model.safetensors` SHA-256 `fdf756fa7fcbe7404d5c60e26bff1a0c8b8aa1f72ced49e7dd0210fe288fb7fe`. Model license: Apache-2.0.
- Trainer: [`training/support-code-lora/train_peft_lora.py`](../training/support-code-lora/train_peft_lora.py) with Python 3.12.14, PyTorch 2.9.1+cpu, Transformers 5.27.1, PEFT 0.22.0. This is real backpropagation through the causal-LM loss and AdamW updates, not the deterministic fake trainer used by Node unit tests.
- Data: [`training/support-code-lora/`](../training/support-code-lora/README.md), MIT-licensed synthetic English support messages. 64 train / 24 held-out examples, 16/6 per category, disjoint message templates between splits, and unique ids/inputs across both splits. No real customer data is present.
- Task: return exactly `{"category": ..., "code": ...}`. The mapping `billing→17`, `technical→29`, `account→43`, `other→58` is in `task.json` but intentionally absent from the system prompt. The arbitrary mapping makes memory of a learned association, rather than generic language labeling, the target skill.
- LoRA: rank 8, alpha 16, dropout 0.05, on all seven attention/MLP projections of **only transformer layer 23** (`q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj`). Trainable parameters: 183,296 of 494,216,064 (0.0371%). Maximum sequence length 128, seed 42, 4 CPU threads. AdamW with weight decay 0.01 and cosine learning-rate decay.
- Evaluation: greedy decoding, at most 32 new tokens. `prompt` disables the LoRA adapter and uses the same base weights and system prompt; `target` enables the adapter. A response is correct only when the parsed JSON object equals the expected object exactly. Strict JSON requires the whole generated answer to parse as JSON.

### Training stages and results

The initial 24-step probe did not improve exact match, so it is retained as a negative result rather than discarded. A second stage resumed those exact adapter weights with a higher learning rate and smaller micro-batches.

| Stage | Start | Added epochs | Optimizer steps | Batch × accumulation | LR | Mean loss, last epoch (micro-batch average) | Train seconds | `prompt` exact | `target` exact | `target` strict JSON |
|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|
| initial | fresh LoRA | 3 | 24 | 4 × 2 | 2e-4 | 0.5829 | 739.5 | 0/24 | 0/24 | 24/24 |
| continuation | initial adapter | 3 | 96 | 2 × 1 | 1e-3 | 0.00754 | 664.1 | 0/24 | **19/24 (79.17%)** | 24/24 |

Prompt-only strict JSON was also 24/24 in both stages. The continuation's mean micro-batch loss by epoch was 0.364, 0.0443, and 0.00754. The script averages its 16 initial-stage micro-batch losses (last-epoch 0.5829); that is not the mean of the 8 logged optimizer-step losses (0.5765). Initial loss moved from 0.894 to 0.566 while still failing every exact match, which is why loss alone is not used as the success criterion.

Per-category continuation exact match: `billing` 6/6, `technical` 6/6, `account` 6/6, `other` 1/6. All five misses were `other` examples: the model emitted the correct code `58` but chose `technical` (3 cases) or `account` (2 cases) as the category. Prompt-only exact match was 0/6 in every category.

### Reading the result

On these 24 held-out, template-disjoint examples, enabling the adapter raised exact match from 0/24 to 19/24 while both modes remained strict-JSON valid. Because the arbitrary code map is absent from the prompt, the observed difference is attributable to the trained adapter in this single run. This is a positive **synthetic specialization** signal, especially for the learned codes, but it does not establish general model quality, production support accuracy, or transfer to other tasks. The initial negative run also shows that completing optimizer steps or lowering loss is not sufficient evidence of a useful adapter.

Limits: one base model, one seed, one synthetic label map, 24 held-out examples, no confidence interval, no human evaluation, no adversarial prompts, and no comparison with other fine-tuning methods. The five `other` errors show a real category-boundary failure.

Raw local artifacts are under the ignored `.smf/training/` directories. The final adapter's `adapter_model.safetensors` is 735,008 bytes with SHA-256 `6eabb171db4238e7c5e0055572fd95a6bf2e51a0effa7458268d432563376621`; the initial adapter is `c3b6b6b88962ac06402cb033969142d32c378ce1d6b07dcc1a366c64579d4e1f`. No adapter weight is committed or uploaded. The sanitized record for both stages, including all retained artifact hashes, loss curves, per-case generations, and verification counts, is [`benchmarks/support-code-peft-qwen2.5-0.5b.json`](../benchmarks/support-code-peft-qwen2.5-0.5b.json). The pre-resume trainer-script hash was not archived; the benchmark records that caveat and links the continuation to the initial adapter by hash.

### Reproduce the PEFT experiment

```sh
python training/support-code-lora/train_peft_lora.py \
  --model-dir <local Qwen2.5-0.5B-Instruct directory> \
  --task-dir training/support-code-lora \
  --output-dir .smf/training/support-code-peft/adapter \
  --threads 4 --epochs 3 --max-length 128 --layers-to-transform 23

python training/support-code-lora/train_peft_lora.py \
  --model-dir <local Qwen2.5-0.5B-Instruct directory> \
  --task-dir training/support-code-lora \
  --output-dir .smf/training/support-code-peft-r2/adapter \
  --resume-adapter .smf/training/support-code-peft/adapter \
  --threads 4 --epochs 3 --batch-size 2 --grad-accum 1 --lr 0.001 \
  --max-length 128 --layers-to-transform 23
```

The script writes raw local absolute paths into its own summaries; publish only a sanitized copy. The model weights and Python packages are external prerequisites, not part of this repository.

## Reproduce

Start a local server with the model and flags above, then from the repository root:

```sh
node bin/smf.mjs eval examples/cases.json --root examples \
  --modes routed,base,target \
  --endpoint http://127.0.0.1:11535/v1 \
  --out .smf/demo-eval.json
```

The output depends on the runtime/model version and CPU scheduling; compare pass/error counts rather than expecting identical millisecond timings. A fresh evaluation should preserve its own output rather than overwrite this recorded file.
