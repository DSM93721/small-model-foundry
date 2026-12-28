# Schemas and CLI reference

All paths in descriptors are relative to their owning directory. Paths are validated and may not escape their workspace or expert directory. Every command prints JSON unless it prints help or `call --raw`.

## `foundry.json`

```json
{
  "schema": "smf.workspace.v1",
  "name": "support-desk",
  "base": {
    "model": "qwen2.5:0.5b",
    "endpoint": "http://127.0.0.1:11434/v1",
    "apiKeyEnv": "SMF_API_KEY",
    "contextTokens": 2048,
    "requestTimeoutMs": 120000
  },
  "routing": { "fallback": "reject" },
  "limits": { "maxInputChars": 12000, "maxOutputTokens": 512, "maxTags": 32 },
  "expertsDir": "experts",
  "traceFile": ".smf/traces.jsonl"
}
```

Required: `schema`, `base.model`, `base.endpoint`. The endpoint must be an absolute `http` or `https` URL and must include the OpenAI-compatible base path (normally `/v1`). `routing.fallback` defaults to `reject`; its other values are `base` or an expert id. Defaults for optional numeric fields are shown above. `apiKeyEnv` is a variable name, never a key value.

## `expert.json`

```json
{
  "schema": "smf.expert.v1",
  "id": "ticket-router",
  "version": "1.0.0",
  "description": "Classify a support ticket.",
  "when": { "intents": ["ticket.triage"], "anyTags": ["support"] },
  "priority": 20,
  "adapter": { "kind": "prompt" },
  "system": "Return one JSON object...",
  "userTemplate": "Ticket:\n{{input}}",
  "response": {
    "format": "json",
    "extract": "strict",
    "schema": { "type": "object", "required": ["category"], "properties": { "category": { "type": "string" } } }
  },
  "decode": { "temperature": 0, "top_p": 1, "seed": 11, "maxTokens": 120 }
}
```

Required: schema, lower-kebab-case id (48 characters max), version, description, system, adapter. `userTemplate` defaults to `{{input}}` and may use only that placeholder. `when` is optional and must contain at least one of `intents`, `anyTags`, `allTags`, `anyKeywords`, `allKeywords`. `priority` is an integer from -10000 to 10000 (default 0). `enabled` defaults to true. An unknown request or descriptor field is an error.

`adapter` is either:

```json
{ "kind": "prompt" }
```

or:

```json
{
  "kind": "lora",
  "file": "adapters/ticket.gguf",
  "servedModel": "smf-ticket",
  "scale": 1.0
}
```

For LoRA, `servedModel` must name a model/alias already served by the endpoint, and the adapter file must have a matching `<file>.lock.json`. `scale` is descriptive serving metadata; the tool does not alter server-side adapter scaling.

`response.format` is `text` (default) or `json`. `response.extract` is `strict` (default) or `fence`. A response schema requires JSON format. `decode.maxTokens` is clamped to the workspace limit. Defaults are temperature 0, top_p 1, seed 0.

`training` is optional:

```json
{
  "dataset": "dataset.jsonl",
  "rank": 4,
  "alpha": 8,
  "modules": ["attn_q", "attn_k", "attn_v", "attn_o"],
  "epochs": 1,
  "learningRate": 0.0001,
  "contextSize": 256,
  "batchSize": 128,
  "seed": 42,
  "threads": 4,
  "valRatio": 0.2,
  "splitSeed": "my-split-v1",
  "baseModelPath": "models/base.gguf",
  "template": "### System\n{{system}}\n\n### User\n{{input}}\n\n### Assistant\n{{output}}\n",
  "command": ["<executable>", "--out", "{output}", "--data", "{trainFile}"]
}
```

`training.dataset` is required when `training` exists. Other values default as shown. A `command` replaces the default trainer argv and may use only: `{trainer}`, `{baseModel}`, `{trainFile}`, `{valFile}`, `{output}`, `{rank}`, `{alpha}`, `{modules}`, `{epochs}`, `{learningRate}`, `{contextSize}`, `{batchSize}`, `{seed}`, `{threads}`. The command is executed without a shell.

## Requests

```json
{ "expert": "ticket-router", "intent": "ticket.triage", "input": "I was charged twice.", "tags": ["support"] }
```

Only those four fields are accepted. `expert`, `intent`, and `tags` are optional. `input` is optional for routing and required for calls. Request files are passed with `--request-file`; CLI flags override/merge with file values (`--tags` appends). Limits are enforced before routing.

## Route object

```json
{
  "schema": "smf.route.v1",
  "mode": "condition",
  "expertId": "ticket-router",
  "servedModel": "qwen2.5:0.5b",
  "requestSha256": "<64 lowercase hex>",
  "fingerprint": "<64 lowercase hex>",
  "candidates": [{ "id": "ticket-router", "priority": 20 }]
}
```

`mode` is `explicit`, `condition`, `priority`, or `fallback`. A base fallback has `expertId: null`.

## Call result

```json
{
  "schema": "smf.call-result.v1",
  "kind": "expert",
  "expertId": "ticket-router",
  "expertVersion": "1.0.0",
  "servedModel": "qwen2.5:0.5b",
  "adapterKind": "prompt",
  "adapterApplied": false,
  "promptOnly": false,
  "content": "{\"category\":\"billing\"}",
  "value": { "category": "billing" },
  "extractor": "strict",
  "finishReason": "stop",
  "usage": { "prompt_tokens": 95, "completion_tokens": 31, "total_tokens": 126 },
  "elapsedMs": 6200
}
```

`value` is present only for JSON responses. A base call has `kind: "base"` and null expert/version fields. A CLI response wraps this as `{schema:"smf.call-response.v1", ok, route, result}`. Usage is passed through from the server and may be null.

## Dataset JSONL

```json
{"id":"sent-01","input":"The update fixed the crash.","output":{"label":"positive"},"group":"product-feedback"}
```

Allowed keys: `id`, `input`, `output`, optional `group`. IDs must be unique; identical inputs across records are rejected; `group` keeps related records in one split. `output` may be a string or a JSON object; objects are canonicalized. Blank lines are ignored. At least four records and two independent groups are required for a prepared dataset.

## Evaluation cases

```json
{
  "schema": "smf.cases.v1",
  "cases": [
    {
      "id": "ticket-01",
      "target": "ticket-router",
      "request": { "intent": "ticket.triage", "input": "I was charged twice." },
      "expect": { "json": { "category": "billing" }, "contains": ["billing"], "notContains": ["refund approved"] }
    }
  ]
}
```

`target` is the labelled expert for the case. `request.expert` is forbidden so that labels cannot bypass routing. `expect.json` performs subset matching for objects, exact length/element matching for arrays, and strict scalar equality. `contains`/`notContains` are case-sensitive substrings. If no checks are supplied, non-empty content is required.

Modes: `routed` (production route), `base` (generic base prompt), `target` (labelled expert, router bypassed), `prompt` (labelled expert's prompt on base weights, LoRA ignored). The summary reports tests completed, passes, errors, route accuracy for `routed`, elapsed time, and error-code counts. These are descriptive counts, not a significance test.

## Trace JSONL

Each call appends an object with schema `smf.trace.v1`, UTC timestamp, operation, outcome, route, expert/model identifiers, usage, elapsed time, and hashes. With the default mode, `content` is omitted and replaced by `contentSha256`; `--raw` trace storage is available through the library API but not exposed as a CLI flag. Tracks live under `.smf/` by default and are not committed by this repository.

## Adapter lock

`<adapter>.lock.json` records schema `smf.adapter-lock.v1`, expert id, workspace-relative adapter file, SHA-256, byte count, and lock time. Calls refuse a missing file, missing lock, id/file mismatch, byte-length mismatch, or digest mismatch.

## CLI summary

| Command | Effect |
|---|---|
| `init [dir]` | Create starter `foundry.json` and a `general` prompt expert |
| `list` | List experts and routing metadata |
| `validate` | Validate descriptors, templates, adapter locks, and datasets; exit 1 if not deployable |
| `route` | Return a route and per-expert match diagnostics without a model call |
| `call` | Route, call, validate, and (by default) trace |
| `dataset <id>` | Write deterministic split files and manifest under `.smf/datasets/<id>` |
| `train <id>` | Print a training plan; `--run` executes it |
| `adapter lock <id>` | Hash an existing LoRA file |
| `adapter modelfile <id> [--out file]` | Generate an Ollama Modelfile for a locked adapter |
| `eval <cases.json>` | Run one or more evaluation modes |
| `doctor [--online]` | Check Node, workspace, adapter/dataset readiness, optional `/models` |
| `audit [dir]` | Scan text for credential-like strings and personal paths |
| `mcp` | Newline-delimited JSON-RPC MCP server on stdio |

Common options: `--root`, `--request-file`, `--input`, `--input-file`, `--expert`, `--intent`, `--tags`, `--endpoint`, `--timeout`, `--no-trace`, `--raw`, `--quiet`, `--out`.

## Error codes

Configuration/input: `INVALID_WORKSPACE`, `INVALID_EXPERT`, `INVALID_REQUEST`, `INVALID_TEMPLATE`, `INVALID_PATH`, `PATH_ESCAPE`, `EXPERT_NOT_FOUND`, `EXPERT_DISABLED`, `DUPLICATE_EXPERT_ID`, `INPUT_TOO_LARGE`, `TOO_MANY_TAGS`, `NO_ROUTE`, `ROUTE_AMBIGUOUS`.

Adapter/call: `ADAPTER_FILE_MISSING`, `ADAPTER_UNLOCKED`, `ADAPTER_LOCK_INVALID`, `ADAPTER_LOCK_MISMATCH`, `ADAPTER_DIGEST_MISMATCH`, `MODEL_TIMEOUT`, `MODEL_UNREACHABLE`, `MODEL_HTTP_ERROR`, `MODEL_BAD_RESPONSE`, `MODEL_JSON_NOT_FOUND`, `OUTPUT_SCHEMA_MISMATCH`.

Data/training: `DATASET_NOT_CONFIGURED`, `DATASET_FILE_MISSING`, `INVALID_DATASET`, `EMPTY_DATASET`, `DUPLICATE_DATASET_ID`, `DATASET_INPUT_DUPLICATE`, `INVALID_SPLIT`, `SPLIT_TOO_SMALL`, `DATASET_TOO_SMALL`, `TRAINING_NOT_CONFIGURED`, `NOT_A_LORA_ADAPTER`, `BASE_MODEL_REQUIRED`, `BASE_MODEL_NOT_FOUND`, `TRAINER_NOT_FOUND`, `TRAINING_LAUNCH_FAILED`, `TRAINING_FAILED`, `TRAINING_NO_ADAPTER`, `ADAPTER_EXISTS`, `INVALID_TRAINING_COMMAND`.

Protocol: `INVALID_TOOL_ARGUMENTS`, standard JSON-RPC `-32600`, `-32601`, `-32602`, `-32603`, `-32700`.
