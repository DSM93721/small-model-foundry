# Verification record

Date: 2026-12-28. Environment: Windows, CPU only, Node.js v26.15.0. This page separates checks actually run from boundaries that remain unverified.

## Automated checks

| Check | Result |
|---|---|
| `node --test` | **52/52 pass**, 0 fail, 0 skipped; includes routing ambiguity/fallback/precedence, adapter locks, JSON strictness, HTTP failures/timeouts, dataset leakage, eval modes, MCP protocol, CLI subprocess tests, privacy scanner |
| `node bin/smf.mjs validate --root examples` | valid, all 3 prompt experts ready |
| `node bin/smf.mjs validate --root examples/lora-workspace` | expected invalid: LoRA file missing in the deliberately incomplete training template |
| `node bin/smf.mjs audit .` | pass, 0 findings |

Test files are the source of truth for counts. The tests use temporary workspaces and synthetic model servers; they do not send real data to an external service.

## Real local inference

Model: `Qwen2.5-0.5B-Instruct` Q4_K_M, 491,400,032 bytes, SHA-256 `74a4da8c9fdbcd15bd1f6d01d621410d31c6fc00986f5eb687824e7b93d7a9db`; runtime: llama.cpp b13368 Windows CPU.

1. Direct routed call with intent `ticket.triage` and a crash/payroll complaint returned `{"category":"technical","urgency":"high","summary":"Payroll app crashes and blocks team"}`. It passed the ticket schema, reported 126 tokens, and elapsed 6.2 s.
2. Twelve-case, three-mode evaluation: [EVALUATION.md](EVALUATION.md). Routed and target each passed 4/12, base passed 0/12, routed labels were 12/12, and one routed call failed schema validation without a retry. The raw per-case record is [`benchmarks/qwen2.5-0.5b-llamacpp-b13368.json`](../benchmarks/qwen2.5-0.5b-llamacpp-b13368.json).

The first real evaluation invocation completed inference but failed while writing its output because the target parent directory did not exist. The CLI now creates output parents; a regression test in `test/cli.test.mjs` covers it. The recorded evaluation is from a clean rerun after the fix.

## Training and adapter boundary

- Verified by tests: deterministic group split and leakage checks; inspectable training argv; unknown placeholder rejection; custom trainer executed without a shell; typed failures for missing base/trainer, non-zero exit, missing output, and overwrite protection; adapter lock creation and digest mismatch; Ollama Modelfile generation; `promptOnly` mode ignoring LoRA; LoRA call path sending the configured served-model alias to a fake HTTP server.
- **Not executed:** gradient training of a real LoRA adapter, because the maintainer's llama.cpp release archive did not contain `llama-finetune-lora`. Consequently, no real-model evidence in this repository claims that a trained LoRA beats a prompt-only expert.
- Adapter training depends on an external trainer. The default argv follows llama.cpp's example documentation but should be checked against the chosen build's `--help`; custom trainer argv is the supported escape hatch.

## Independence and scope

The implementation, tests, real inference run, and documentation were produced by the same maintainer agent. A fresh verifier's result is recorded below once available. This is not a formal security audit. Linux and macOS are covered by the CI workflow definition, not by a local run here.

<!-- INDEPENDENT_START -->
## Fresh independent verification

Date: 2026-12-28. A fresh subagent (`verify-foundry`) with no authoring context read the verification packet and repository, reran the checks, recomputed the evaluation from the raw benchmark JSON, and reviewed docs for overclaim. It did not modify files.

It marked **C1–C8 PASS**: 52/52 tests; examples valid; LoRA template invalid as intended; evaluation counts and per-expert tallies reproduced (routed and target 4/12, base 0/12, labels 12/12, one schema error); routing fail-closed and independent of directory order; docs disclose the weak 0.5B accuracy and absent real gradient training; audit 0 findings across 49 files; no runtime dependencies or `dsh-superop` references; shell-free argv execution and adapter-lock handling verified.

One wording issue was raised: an earlier README sentence could be read as suggesting the failed case was later passed. It was corrected to state that the schema-invalid call was not retried. The verifier's stated limits: no Git metadata/history was available locally, and no live model endpoint was available to rerun inference independently. Those limits do not affect the test, privacy, or raw-benchmark recount results.
<!-- INDEPENDENT_END -->
