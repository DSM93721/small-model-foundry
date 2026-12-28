# Small Model Foundry for DSH

This bundle registers four Host tools so a DSH model can actually discover and operate the local small-model stack:

| Tool | Effect |
|---|---|
| `smf_experts` | List the base endpoint, experts, their routing conditions, and training/adapter readiness. |
| `smf_route` | Preview the deterministic expert choice without inference. |
| `smf_call` | Route, call the configured local OpenAI-compatible endpoint, validate the response, and trace hashes. |
| `smf_train` | Build a deterministic dataset/training plan; `run:true` starts the declared real trainer and locks the adapter. |

The default workspace is this package's `examples/` directory. It contains three prompt-only experts, so listing and routing work offline but `smf_train` returns `TRAINING_NOT_CONFIGURED` there. To use another workspace, set an absolute `workspace` on the `tool-small-model-foundry` row in your DSH profile patch layer and reload the profile, for example:

```yaml
- id: tool-small-model-foundry
  config:
    workspace: /absolute/path/to/your/workspace
```

[`examples/lora-workspace/`](../examples/lora-workspace) is a trainable LoRA template for inspecting `smf_train` plans; its adapter and external trainer are intentionally absent. The real PEFT recipe uses a Python command rather than `smf_train` because it saves a multi-file adapter directory and runs its own held-out evaluation. See [Training](TRAINING.md) and [Evaluation](EVALUATION.md).

## When a model should call the small model

The tool descriptions make the delegation contract visible: use `smf_call` when the user explicitly asks for a local small model or when the task matches an expert's `when` conditions. `smf_route` answers only *which* expert should handle a task; it does not decide whether delegation is appropriate. The host model remains the delegator, and the router remains deterministic after delegation.

Install/enable this bundle in DSH, then use a new session (or a fresh agent turn that reloads tools) so the `smf_experts`, `smf_route`, `smf_call`, and `smf_train` tools are in the visible tool catalog. The model server named in the workspace must be running for `smf_call`; `smf_experts` and `smf_route` work offline. `smf_call` forwards host cancellation to its in-flight HTTP request.

## Local training

An expert with a `training` block and a LoRA adapter can be trained through `smf_train`. Without `run:true` it writes data splits and returns the exact argv plan. With `run:true` it executes a configured trainer asynchronously without a shell, forwards host cancellation to the child process, requires a non-empty adapter file at the declared path, and records SHA-256 in the adapter lock. Training can take minutes to hours; check the plan first and ensure the trainer and base model are available locally.

No weights are needed for routing or prompt experts. Adapter files should be served as the model alias declared in `expert.json`; the tool verifies the local adapter digest but does not manage server-side loading.

For usage details, dataset format, evaluation modes, and license/privacy gates, see the package [README](../README.md), [Training](TRAINING.md), and [Evaluation](EVALUATION.md).
