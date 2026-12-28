# Small Model Foundry

**One local base model. Many lightweight experts. A deterministic router your agent can audit.**

[中文说明](README.zh-CN.md) · [Design](docs/DESIGN.md) · [Schemas and CLI](docs/SCHEMAS.md) · [Training](docs/TRAINING.md) · [Evaluation](docs/EVALUATION.md) · [Verification](docs/VERIFICATION.md)

Small Model Foundry (`smf`) is a dependency-free Node.js toolkit for agents that need to **train and call specialized local small models without multiplying base models or surrendering routing to another model**. It separates four concerns:

1. **Shared base** — one OpenAI-compatible endpoint and one base weight set.
2. **Lightweight experts** — prompt adapters or LoRA adapters with explicit schemas and decoding limits.
3. **Deterministic routing** — explicit id, matching rules, unique priority, configured fallback; ties are errors, never silent guesses.
4. **Operating evidence** — seed-stable dataset splits, inspectable trainer argv, adapter SHA-256 locks, typed failures, hashed traces, and a four-mode evaluation harness.

It ships a CLI and an optional MCP stdio server (`smf_route`, `smf_call`), so a large model can operate the local small-model stack through structured tool calls.

## Status

- **Version:** 0.1.0, MIT licensed, no npm runtime dependencies.
- **Tests:** 52 Node tests pass with `node --test`.
- **Real local inference:** verified with `Qwen2.5-0.5B-Instruct` Q4_K_M and `llama.cpp b13368` on CPU. A routed ticket-triage call returned valid schema-checked JSON in 6.2 s with 126 reported tokens.
- **Real training boundary:** the toolkit prepares datasets, plans and executes a configured trainer, locks the resulting adapter, and calls a locked LoRA alias. The maintainer's runtime archive did not include `llama-finetune-lora`, so gradient training on this host was **not** executed; trainer invocation was verified with a deterministic test trainer. See [Training](docs/TRAINING.md).
- **Scope of the evaluation:** 12 synthetic tasks, one 0.5B model, one runtime, one run. Results are descriptive smoke evidence, not a claim of general superiority.

## Not a change to dsh-superop

This is a **new, separate repository and tool**. It does not modify or depend on `dsh-superop`, DeepSeek Harness, or any agent framework. `dsh-superop` remains a deterministic reasoning/audit tool surface; this project owns the local small-model lifecycle: expert descriptors, routing, training recipes, adapter locks, evaluation, and MCP access.

## Install and first call

Requirements: Node.js 20.11+ and any local OpenAI-compatible `/v1` chat-completions server. The repository has no `npm install` step.

```sh
git clone https://github.com/DSM93721/small-model-foundry.git
cd small-model-foundry
node --test
node bin/smf.mjs validate --root examples
```

Start a local server with a small model. The verified configuration used [Qwen2.5-0.5B-Instruct-GGUF](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF):

```sh
llama-server -m qwen2.5-0.5b-instruct-q4_k_m.gguf \
  --host 127.0.0.1 --port 11535 -c 1024 -t 4 --parallel 1
```

Route and call through the router:

```sh
node bin/smf.mjs call --root examples \
  --intent ticket.triage \
  --input "The app crashes every time I open payroll and blocks the team." \
  --endpoint http://127.0.0.1:11535/v1
```

The output includes the route, the expert and model used, the parsed JSON value, token usage, and elapsed time. `--raw` prints only generated text. For Ollama, import the GGUF, edit `examples/foundry.json` to use `qwen2.5:0.5b` and `http://127.0.0.1:11434/v1`, then use the same command. `npm link` exposes the command as `smf`.

## How a request is routed

```text
explicit expert id
  > all matching rules
  > unique highest priority among matches
  > configured fallback: reject | base | expert id
```

Rules are a conjunction of optional clauses: `intents` (normalized exact), `anyTags`, `allTags`, `anyKeywords`, and `allKeywords`. Comparison uses NFKC, trim, lowercase; keywords are lexical substrings. No LLM judge, embedding, RNG, clock, or directory order takes part.

If two experts tie for the highest matching priority, the call fails with `ROUTE_AMBIGUOUS`. There is no first-match shortcut. `node bin/smf.mjs route --root examples --intent ticket.triage --input "..."` returns the chosen route plus a per-expert explanation without calling a model.

Routing is deterministic. Model output is not promised to be bit-identical across servers, hardware, or quantizations; the runtime sets temperature 0, top-p 1, and a fixed seed, and records what was sent.

## An expert is a declarative contract

```json
{
  "schema": "smf.expert.v1",
  "id": "ticket-router",
  "version": "1.0.0",
  "description": "Classify a support ticket.",
  "when": { "intents": ["ticket.triage"] },
  "priority": 20,
  "adapter": { "kind": "prompt" },
  "system": "Return exactly one JSON object with category, urgency, and summary.",
  "userTemplate": "Ticket:\n{{input}}",
  "response": {
    "format": "json",
    "extract": "strict",
    "schema": {
      "type": "object",
      "required": ["category", "urgency", "summary"],
      "properties": {
        "category": { "enum": ["billing", "technical", "account", "other"] },
        "urgency": { "enum": ["low", "normal", "high"] },
        "summary": { "type": "string" }
      }
    }
  },
  "decode": { "temperature": 0, "top_p": 1, "seed": 11, "maxTokens": 120 }
}
```

Three prompt experts ship in [`examples/`](examples): ticket triage, invoice extraction, and reply drafting. All share one 0.5B base. A fourth, intentionally incomplete LoRA template lives in [`examples/lora-workspace/`](examples/lora-workspace); `validate` reports its missing adapter until training and locking are done.

Production calls either receive one strict JSON value or fail with `MODEL_JSON_NOT_FOUND` / `OUTPUT_SCHEMA_MISMATCH`. Prose-wrapped JSON is rejected unless the expert explicitly chooses `extract: "fence"`. There are no automatic retries, and API keys are read from environment variables, never stored in descriptors.

## Agent access through MCP

`node bin/smf.mjs mcp --root <workspace>` speaks newline-delimited JSON-RPC over stdio and exposes exactly two tools:

- `smf_route` — inspect the route without inference;
- `smf_call` — route, call, validate, and return content plus route and usage.

Example client entry:

```json
{
  "mcpServers": {
    "small-model-foundry": {
      "command": "node",
      "args": ["<repo>/bin/smf.mjs", "mcp", "--root", "<workspace>"]
    }
  }
}
```

The MCP server serializes calls, resolves the workspace once per process, and removes raw content from traces by default. Tool arguments are limited to `expert`, `intent`, `input`, and `tags`. See [Design](docs/DESIGN.md) for the trust boundary.

## Training an adapter

Training operates on **adapters over the shared base**, not new base models.

```sh
node bin/smf.mjs dataset sentiment-lora --root examples/lora-workspace
node bin/smf.mjs train sentiment-lora --root examples/lora-workspace \
  --base-model <path/to/base.gguf>
node bin/smf.mjs train sentiment-lora --root examples/lora-workspace \
  --base-model <path/to/base.gguf> --run
```

Without `--run`, `train` prints a complete argv plan and writes deterministic train/validation artifacts. With `--run`, it executes an argv array without a shell, requires a non-empty adapter at the declared path, and writes `<adapter>.lock.json` with SHA-256 and byte length. Existing adapters require `--overwrite`.

The default plan targets llama.cpp's optional `llama-finetune-lora` example. An expert can instead declare any custom trainer with `training.command` and placeholders such as `{baseModel}`, `{trainFile}`, and `{output}`. Unknown placeholders fail before launch.

Lock a separately trained adapter with `smf adapter lock <id>`, then generate an Ollama blueprint:

```sh
node bin/smf.mjs adapter modelfile sentiment-lora --root examples/lora-workspace --out Modelfile
ollama create smf-sentiment -f Modelfile
```

Calls check the adapter digest, but the model server must already serve `expert.adapter.servedModel` over the same base. The foundry does not claim to own model loading, eviction, or server-side LoRA scaling. Details and the training evidence boundary are in [Training](docs/TRAINING.md).

## Compare before and after

```sh
node bin/smf.mjs eval examples/cases.json --root examples \
  --modes routed,base,target --endpoint http://127.0.0.1:11535/v1 \
  --out benchmark.json
```

- **routed** — production route and selected expert;
- **base** — generic assistant prompt on the base model, no specialist prompt;
- **target** — labelled expert with routing bypassed (routing ceiling);
- **prompt** — labelled expert prompt on base weights, ignoring its LoRA file.

The harness reports passes, errors, routed label accuracy, error codes, elapsed time, and token usage per case. It grades JSON by recursive subset matching (arrays must match exactly), explicit substring checks, and a non-empty fallback. Read [Evaluation](docs/EVALUATION.md) for the recorded smoke result and its limits.

<!-- EVAL_SUMMARY_START -->
**Recorded smoke result:** 12 synthetic tasks; `routed` passed 4/12 (33.33%) and `target` 4/12, while the generic `base` baseline passed 0/12. All 12 routed labels were correct. One routed call failed schema validation and was not retried. Routing introduced no loss relative to the labelled expert, and the specialist contract produced more usable JSON—but the 0.5B model still missed most task expectations. Per-case evidence and interpretation: [Evaluation](docs/EVALUATION.md).
<!-- EVAL_SUMMARY_END -->

## Privacy and safety checks

`node bin/smf.mjs audit .` scans text files for credential-like strings, personal home paths, and email addresses, reporting only file/pattern/line. The project ships no model weights, adapters, API keys, user data, or session identifiers. Traces store content hashes by default, and `.smf/` is ignored. Every documented command and rendered display uses placeholders rather than a particular machine's home directory.

The workspace and trainer command are trusted local configuration; model output is untrusted input. This is not a sandbox for hostile descriptors or model servers. See [Contributing](CONTRIBUTING.md) for invariants that must not be weakened.

## Repository layout

| Path | Contents |
|---|---|
| `bin/smf.mjs`, `src/` | CLI, router, runtime, schema validation, dataset/training, evaluation, MCP, privacy |
| `examples/` | Three prompt experts sharing one base, 12 evaluation cases, and a LoRA training workspace template |
| `test/` | 52 dependency-free tests, including adversarial routing and failure-path coverage |
| `docs/` | Design, schemas, training/evidence boundary, evaluation, verification |
| `benchmarks/` | Recorded real-model smoke evaluation from a synthetic task set |
| `.github/workflows/test.yml` | Node 20/22 tests on Linux, Windows, and macOS |

## Boundaries

- One endpoint and one base model per workspace. Serving several LoRA aliases concurrently is the model server's responsibility; resident memory is not managed here.
- Routing conditions are explicit labels/tags/keywords, not semantic understanding. Ambiguous requests must be labeled or rejected.
- Training depends on an external trainer. A training plan is not proof that an adapter improves behavior; the four-mode evaluation is the check.
- The recorded evaluation is a small synthetic smoke test, not a benchmark of general model quality, net cost, or superiority over other routers.
- No trained weights or adapters are included. Publishing a trained adapter is a separate release gate: base/data license review, clean-data provenance, adapter hash, held-out results, and a privacy review of the exact training file. A LoRA file is not made privacy-safe by text-scanning its filename, and weight files should not be committed to Git. See [Training](docs/TRAINING.md#publishing-trained-weights-and-adapters).
- Node 26.15.0 on Windows was directly tested here. The included CI matrix targets Linux, Windows, and macOS on Node 20 and 22; `import.meta.dirname` in tests requires Node 20.11 or newer.

## License

MIT. See [LICENSE](LICENSE). Model weights and trainers retain their own licenses and are not redistributed.
