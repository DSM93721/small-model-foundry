# Design

Small Model Foundry is a local control plane for **one base model and several narrow behaviors**. It is intentionally smaller than a model-serving framework: the model server owns weights, batching, and memory; the foundry owns contracts, routing, validation, training recipes, and evidence.

## Separation from other tools

The core toolkit is standalone. It does not import, patch, install, or require `dsh-superop`, DeepSeek Harness, or an agent framework for CLI or MCP use. Its command-line interface is the primary surface; an optional MCP stdio server exposes two tools to any MCP-capable agent. A separate opt-in Host bundle registers four tools in DeepSeek Harness while reusing the same router and workspaces. The core runtime requirements are Node.js 20+ and an OpenAI-compatible local inference endpoint.

## Components

```text
 request {expert?, intent?, input, tags?}
                    |
          +---------v----------+
          | deterministic      |  explicit id
          | router             |  > all matching rules
          | (no model, no RNG) |  > unique highest priority
          +---------+----------+  > configured fallback / reject
                    |
             one expert descriptor
                    |
       +------------+-------------+
       |                          |
  prompt adapter            LoRA adapter
  system + template         system + template + servedModel alias
       |                          |
       +------------+-------------+
                    |
       OpenAI-compatible /v1/chat/completions
       (Ollama, llama.cpp, or another local server)
                    |
       JSON extraction + schema validation + budgets
                    |
          typed result + hashed trace
```

### Shared base

`foundry.json` names one base model, one endpoint, and workspace-wide limits. Every expert uses that endpoint. Prompt experts use the base model directly. LoRA experts point to a `servedModel` alias that the local server has been configured to serve **over the same base weights**. The foundry does not upload, download, or silently swap weights, and it does not claim that several adapters are resident at once.

This gives an agent a stable calling convention while keeping the expensive part—the base model—shared. It also makes the resource tradeoff explicit: adapters are small on disk, but a server may load or evict them according to its own policy.

### Lightweight experts

An expert is a directory containing `expert.json`. Its behavior is declared, not hidden in code:

- routing conditions and priority;
- prompt adapter or LoRA adapter reference;
- system instruction and user template;
- decoding defaults;
- optional JSON Schema response contract;
- optional dataset and training parameters.

All descriptor paths are relative to the expert directory. Relative paths that escape it are rejected.

### Deterministic routing

Routing is a pure function of the workspace descriptors and a normalized request. It never calls a model and never uses randomness, embeddings, token counts, clock time, or directory iteration order.

Normalization applies Unicode NFKC, trims text, lowercases intent/tag/keyword comparisons, deduplicates tags, and sorts tags. The request hash is SHA-256 over canonical JSON (object keys sorted recursively).

Precedence, in order:

1. **Explicit `expert`.** The named expert must exist and be enabled. No condition is checked.
2. **All matching conditions.** A rule matches only when every present clause matches: `intents` (exact after normalization), `anyTags`, `allTags`, `anyKeywords` (case-insensitive substring), and `allKeywords`. Clauses inside one field have the semantics implied by the field name.
3. **Unique highest priority.** If several rules match and exactly one has the highest integer priority, it wins. The response includes all candidates in priority order.
4. **Ambiguity is an error.** If multiple rules tie for highest priority, `ROUTE_AMBIGUOUS` is returned. There is no first-directory-wins or first-declared-wins rule.
5. **Fallback.** With no match, `routing.fallback` is one of `reject` (`NO_ROUTE`), `base` (call the shared base with a generic assistant instruction), or an enabled expert id.
6. An expert without `when` is reachable only by explicit id or as a named fallback.

Keywords are lexical on purpose. They are easy to inspect and reproduce; they are not a claim about meaning. Use `intent` for structured callers and tags for coarse domain selection. Do not use natural-language guesswork where a caller can provide a label.

The route record contains `mode`, `expertId`, `servedModel`, `candidates`, `requestSha256`, and `fingerprint`. The fingerprint hashes only routing-relevant fields (enabled, priority, conditions, fallback). Editing prose does not change it; editing routing policy does.

### Calls and validation

The runtime sends one non-streaming chat completion. Defaults are `temperature: 0`, `top_p: 1`, `seed: 0`; expert `decode` values override them. Output tokens are capped by the workspace limit even if an expert asks for more. Input characters, tag count, and request time are bounded.

`response.format: "json"` enables `response_format: {type: "json_object"}` and extraction:

- `extract: "strict"` (default) requires the entire assistant message to be one JSON value;
- `extract: "fence"` also accepts exactly one fenced code block containing JSON.

A `loose` extractor exists only for the generic base baseline during evaluation. Production calls never extract JSON from arbitrary prose.

When `response.schema` is present, the value is checked against a small JSON Schema subset: type, enum, const, required, properties, additionalProperties, items, array/string length bounds, numeric bounds, anyOf, and oneOf. Schema errors are returned with up to 20 paths and do not silently repair the output.

HTTP errors are not retried. A failed call is more useful than an invisible second sample when comparing behavior. The API key, when configured through `apiKeyEnv`, is read from the environment or MCP process environment and is redacted from error bodies.

### Determinism boundary

Routing, normalization, hashing, dataset splitting, grading, and fingerprinting are deterministic. Model completions are not guaranteed to be bit-identical across runtimes, quantization formats, CPU instruction sets, threads, or versions, even with temperature zero. The tool makes the request and route auditable; it does not turn a stochastic model into a pure function.

### Failure policy

All failures are typed. Configuration and request errors exit with code 2; validation and privacy failure exit with code 1. Stdout is reserved for the documented JSON object (or raw text with `call --raw`). Errors are a JSON object on stderr:

```json
{"ok":false,"error":{"code":"ROUTE_AMBIGUOUS","message":"...","details":{}}}
```

There is no partial success: model output is either validated or reported as an error. The evaluation command intentionally records per-case errors and completes the report.

### State and concurrency

The CLI is stateless apart from generated files. `call` appends one JSONL trace unless `--no-trace`; by default only hashes of input/output are stored, never raw content. Dataset and training artifacts live under `.smf/`, which is ignored by Git. The MCP server reads the workspace once per process and serializes calls in arrival order. Multi-process trace interleaving is not locked; use separate trace files for parallel orchestrators.

### Trust boundary

The workspace and trainer command are trusted local configuration. Trainer commands are argv arrays executed without a shell, but they still run as the current user. Model output is untrusted data: it is parsed with a bounded extractor and an allow-listed schema subset, never evaluated as code. The local endpoint URL is operator-controlled. This project is not a sandbox for untrusted workspaces or untrusted model servers.
