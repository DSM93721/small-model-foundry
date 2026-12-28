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

The test does **not** establish that a LoRA adapter improves over its prompt-only counterpart, because no trained adapter was available in this environment. That comparison is implemented as `--modes prompt,target` and should be run with a locked adapter before making such a claim. The evaluation also does not include human grading, multilingual tasks, adversarial prompt injection, or independent live endpoint baselines.

## Reproduce

Start a local server with the model and flags above, then from the repository root:

```sh
node bin/smf.mjs eval examples/cases.json --root examples \
  --modes routed,base,target \
  --endpoint http://127.0.0.1:11535/v1 \
  --out .smf/demo-eval.json
```

The output depends on the runtime/model version and CPU scheduling; compare pass/error counts rather than expecting identical millisecond timings. A fresh evaluation should preserve its own output rather than overwrite this recorded file.
