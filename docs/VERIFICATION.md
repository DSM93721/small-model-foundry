# Verification record

Date: 2026-12-28 (Asia/Shanghai). Environment: Windows, 8 GB RAM, Intel Core i5-9300H (4 cores / 8 logical threads), CPU only, Node.js v26.15.0, DSH 0.4.0-rc.1. This page separates checks actually run from boundaries that remain unverified.

## Automated checks

| Check | Result |
|---|---|
| `node --test` | **60/60 pass**, 0 fail, 0 skipped. Covers DSH registration and cleanup, HTTP/trainer cancellation, dataset duplicate-input rejection, real-child async trainer success/cancel, routing ambiguity/fallback/precedence, adapter locks, JSON strictness, failures/timeouts, eval modes, MCP, CLI subprocesses, privacy scanner |
| `node bin/smf.mjs validate --root examples` | valid; three prompt experts ready |
| `node bin/smf.mjs validate --root examples/lora-workspace` | expected invalid (exit 1): LoRA adapter file is intentionally missing from the training template |
| `node bin/smf.mjs audit .` | pass; 0 findings across the repository's scanned text files |
| `npm pack --dry-run --json` | package includes Host patch, runtime, locales, icon, detail documents, docs, training recipe, and benchmark evidence; local `.smf` artifacts remain in the ignored workspace but are excluded from the tarball |

Tests use temporary workspaces, synthetic model servers, and deterministic subprocess trainers. They do not send data to external services. Test count and audit totals are observations from this run; the tests and privacy scanner are the source of truth.

## DSH plugin installation and live use

- The running Harness reports version `0.4.0-rc.1`, matching the bundle's `engines.dsh` range `^0.4.0-rc.1`.
- The current desktop profile's package manifest selects bundle `small-model-foundry` as a local link. `plugin_manager list_plugins` reports `include:tool-small-model-foundry` with `enabled: true`, `fiberPhase: "active"`, and module path resolving to this package's `src/dsh-plugin.mjs`.
- Re-enabling that exact row with `plugin_manager set_plugin` returned `application: "applied"`, `changed: false`, `warnings: []`.
- Live `cordis_inspect Tool.listTools` contains all four names: `smf_experts`, `smf_route`, `smf_call`, `smf_train`. `smf_experts` returned 3 enabled, 3 routable prompt experts. `smf_route` returned `invoice-extract` for `invoice.extract` and `ticket-router` for `ticket.triage` in condition mode.
- With the local Qwen2.5-0.5B Q4_K_M llama.cpp server on `127.0.0.1:8080`, live `smf_call` returned `{"category":"technical","urgency":"high","summary":"Payroll app crashes and blocks team"}`, `finishReason: "stop"`, 126 total tokens, 5,224 ms. The appended trace was `ok: true`, `op: "dsh_call"`, and contained hashes/usage rather than raw content.
- The default workspace is prompt-only. `smf_train` planning, validation, async child execution, and cancellation are covered by the 60 tests with temporary workspaces, including a real child Node trainer; `smf_train run:true` was **not** executed against the real PEFT Python trainer from the live profile. The real experiment uses the documented Python entry point directly.
- Localized metadata files parse, each points to an existing detail document, and the SVG icon is below the 256 KiB limit. Visual rendering inside the Plugin Manager UI was not independently inspected.

## Real PEFT LoRA training and held-out evaluation

Both stages were real PyTorch/PEFT training on CPU with cross-entropy gradients, AdamW updates, adapter saving, and a same-prompt/same-base evaluation with the adapter disabled versus enabled. Details and limitations are in [EVALUATION.md](EVALUATION.md); the sanitized per-case and hash record is [`benchmarks/support-code-peft-qwen2.5-0.5b.json`](../benchmarks/support-code-peft-qwen2.5-0.5b.json).

| Stage | Optimizer steps | Train seconds | Mean loss, last epoch | Prompt exact | Target exact | Target strict JSON |
|---|---:|---:|---:|---:|---:|---:|
| initial | 24 | 739.5 | 0.5829 | 0/24 | 0/24 | 24/24 |
| continuation from initial adapter | 96 | 664.1 | 0.00754 | 0/24 | **19/24** | 24/24 |

The initial adapter's `adapter_model.safetensors` SHA-256 is `c3b6b6b88962ac06402cb033969142d32c378ce1d6b07dcc1a366c64579d4e1f`; the final continuation adapter is `6eabb171db4238e7c5e0055572fd95a6bf2e51a0effa7458268d432563376621`. Both are 735,008 bytes. The final adapter remains local under `.smf/training/support-code-peft-r2/adapter` and is not committed or uploaded. The initial negative result is retained in the evidence.

The continuation's 5 errors are all in the `other` category; it outputs the correct code `58` but chooses `technical` (3) or `account` (2). This is a real category-boundary failure. Scope: one base model, one seed, one synthetic mapping, 24 held-out examples, no confidence interval, and no general model-quality claim.

## Real local inference (prompt-expert smoke)

Model: `Qwen2.5-0.5B-Instruct` Q4_K_M, 491,400,032 bytes, SHA-256 `74a4da8c9fdbcd15bd1f6d01d621410d31c6fc00986f5eb687824e7b93d7a9db`; runtime: llama.cpp b13368 Windows CPU.

1. A direct routed ticket call returned schema-valid JSON with 126 reported tokens in 6.2 s in the earlier recorded run. The live DSH call in this release reproduced the same 126-token total in 5.224 s.
2. Twelve-case, three-mode evaluation: [EVALUATION.md](EVALUATION.md). Routed and target each passed 4/12, base passed 0/12, routed labels were 12/12, and one routed call failed schema validation without retry. Raw record: [`benchmarks/qwen2.5-0.5b-llamacpp-b13368.json`](../benchmarks/qwen2.5-0.5b-llamacpp-b13368.json).

The first real evaluation invocation in the earlier release completed inference but failed while writing output because the target parent directory did not exist. The CLI now creates output parents; a regression test covers it. The recorded inference evaluation is from the clean rerun after that fix.

## Training surfaces and boundaries

- `smf_train` is tested for deterministic group splits, inspectable argv, unknown placeholder rejection, shell-free custom trainer execution, async execution, cancellation propagation to the child, typed failure paths, overwrite protection, and adapter lock creation. Its optional default external llama.cpp trainer binary is not shipped.
- The included Python PEFT recipe is real and was run; it writes a multi-file adapter directory and its own eval files, whereas `smf_train` expects one non-empty adapter file at `{output}`. They are documented as separate surfaces.
- No trained weights are committed. Publishing an adapter artifact would require an explicit release decision plus that artifact's own license/data/digest/privacy review.

## Independence and scope

The implementation, tests, inference, training, and documentation were produced by the maintainer agent. A fresh read-only verifier's result is recorded below. This is not a formal security audit. CI matrix definitions cover Linux/macOS/Windows with Node 20/22, but the local direct run here was Node 26.15.0 on Windows.

<!-- INDEPENDENT_START -->
## Fresh independent verification

Date: 2026-12-28. A fresh read-only subagent (`verify-smf-final`) read the verification packet, original raw artifacts, source, profile, and sanitized benchmark. It reran the 60 tests, both validations, privacy audit, and npm pack dry-run; recomputed per-case counts, strict-JSON counts, category tallies, adapter hashes, resume linkage, dataset/task hashes, and log-derived loss curves.

It marked **C1–C6 PASS** and found no material defect or overclaim: 60/60 tests; 51-file package with no `.smf`, pycache, `.safetensors`, or `.gguf`; plugin row active with four live-visible tools and corroborated `smf_call`; initial 0/24 retained; continuation 19/24 vs prompt 0/24 with strict JSON 24/24; all five target misses in `other` with correct code `58`; docs disclose one-seed/synthetic/24-case limits and the separate `smf_train`/PEFT surfaces.

Its non-blocking caveat: the initial last-epoch mean loss is the mean of 16 micro-batch losses, not the mean of 8 logged optimizer-step losses. [EVALUATION.md](EVALUATION.md) now states that distinction explicitly; wording about retained hashes and tarball exclusion was also corrected. After the correction the same verifier re-read the changed passages and confirmed the verdicts remain unchanged.
<!-- INDEPENDENT_END -->
