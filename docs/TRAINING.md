# Dataset preparation and training

The foundry trains **adapters, not new base models**. The stable base stays in place; a specialist adds a small prompt contract or a LoRA file. This keeps storage and switching costs low, and makes it possible to compare a specialist against the untouched base.

## Dataset

Use JSONL, one object per line:

```json
{"id":"ticket-001","input":"I was charged twice.","output":{"category":"billing","urgent":false}}
```

`output` may also be a string. Objects are written in canonical JSON. Each record needs a unique id and a unique input. On Windows/macOS/Linux the same inputs produce the same canonical bytes.

Optional `group` keeps examples together. If two records share a group, they always land in the same split. This prevents paraphrases of one scenario from appearing on both sides of a train/validation boundary.

## Deterministic split

`smf dataset <expert-id>` writes:

```text
.smf/datasets/<expert-id>/
  train.jsonl  val.jsonl
  train.txt    val.txt
  manifest.json
```

Groups are ranked by `sha256(splitSeed + NUL + group)`. The first `round(groupCount * valRatio)` groups—clamped to leave at least one group on each side—form validation. There is no use of the clock, random state, or filesystem ordering. The manifest records the source dataset hash, template hash, validation group names, counts, and SHA-256/byte counts of all generated files.

At least four records and two independent groups are required. An input shared by two ids is rejected as a leakage risk. The validation split is written for evaluation; the default trainer is given `train.txt` only.

## From dataset to adapter

`smf train <expert-id>` prints a plan by default. Passing `--run` executes it. A plan includes the resolved base model, trainer availability, dataset manifest, output path, hyperparameters, and the exact argv array. The default plan targets the optional `llama-finetune-lora` example from [llama.cpp's training documentation](https://github.com/ggml-org/llama.cpp/blob/14c66d951e1323732d6aac54a4dfdae28ed661b9/examples/training/README.md):

```text
llama-finetune-lora -m <base.gguf> -f <train.txt> -ngl 0
  --lora-rank 4 --lora-alpha 8 --lora-modules attn_q,attn_k,attn_v,attn_o
  --output-adapter <expert>/adapters/<name>.gguf
  -c 256 -b 128 -ub 128 -lr 0.0001 --epochs 1 --seed 42 -t 4
```

Trainer flags can differ between llama.cpp builds. Check the trainer's `--help` and override with either `--trainer` or an expert's `training.command`. The project does **not** vendor or redistribute a trainer binary. In the maintainer's environment, the `llama.cpp b13368` Windows CPU release archive did not include `llama-finetune-lora`; the default `smf_train --run` path therefore remains verified with a deterministic subprocess trainer, not that optional binary. A separate real CPU PEFT experiment is included in [`training/support-code-lora/`](../training/support-code-lora/README.md): it performs actual backward passes, AdamW updates, adapter saving, and held-out evaluation against a prompt-only baseline. The two surfaces are intentionally separate today: `smf_train` expects one adapter file at `{output}`, while the PEFT script saves a PEFT adapter directory and its own evaluation evidence. Run the chosen trainer on the target hardware and inspect the produced adapter before serving it.

### Custom trainer

Any executable can be used if it follows an argv contract. No shell is used; each argument is passed directly.

```json
{
  "training": {
    "dataset": "dataset.jsonl",
    "command": [
      "C:/tools/my-trainer.exe",
      "--base", "{baseModel}",
      "--data", "{trainFile}",
      "--out", "{output}",
      "--steps", "200",
      "--seed", "{seed}"
    ]
  }
}
```

Placeholders are listed in [SCHEMAS.md](SCHEMAS.md). Unknown placeholders fail before execution. The command runs from the workspace root with the current environment and a 24-hour default timeout. A successful trainer must exit 0 and leave a non-empty adapter at the exact `{output}` path. Anything else is a typed failure. `--overwrite` is required to replace an existing adapter.

## Lock and serving

After a successful `--run`, the foundry writes `<adapter>.lock.json` with the SHA-256 and byte length. For an adapter trained elsewhere, run:

```sh
smf adapter lock ticket-lora --root <workspace>
```

Calls refuse to use an adapter whose file or lock is missing or mismatched.

A call sends `expert.adapter.servedModel` as the `model` field. The foundry does not load weights itself. For an Ollama endpoint, generate a blueprint:

```sh
smf adapter modelfile ticket-lora --root <workspace> --out <workspace>/experts/ticket-lora/Modelfile
ollama create smf-ticket -f <workspace>/experts/ticket-lora/Modelfile
```

The generated Modelfile contains `FROM <base model>`, `ADAPTER <absolute adapter path>`, and `PARAMETER num_ctx <workspace context>`. The `servedModel` in `expert.json` must equal the name given to `ollama create` (for example `smf-ticket`). The base model must already be present locally. The tool verifies your adapter bytes; it cannot independently inspect whether the server loaded the alias, applied a scale, or evicted it afterwards. Confirm adapter inference in the server logs before treating an evaluation as adapter evidence.

## Prompt-only comparison

Before paying for training, evaluate whether a prompt expert is enough. `smf eval cases.json --modes routed,base,target,prompt` runs:

- `prompt`: the labelled expert's system/template on **base weights**, ignoring its LoRA file;
- `target`: the labelled expert with its adapter served by the configured server;
- `base`: generic assistant prompt, no specialist instructions;
- `routed`: production routing, including labels supplied by the caller.

If `target` does not beat `prompt`, the adapter has not demonstrated value on that evaluation set. If `routed` loses to `target`, routing conditions or caller labels are the problem. Report each mode separately; do not collapse them into one "accuracy".

## Practical guidance

- Start with 20–200 narrow examples and rank 4–8. Attention-only LoRA is the cheapest useful starting point.
- Hold out whole groups, not random rows from the same scenario.
- Prefer schema-validated JSON and short outputs for small models. Validate at call time; do not trust a producer's claim that its model "always outputs JSON".
- Measure latency and tokens per case, not just stored adapter size. One resident base with several prompt experts can be cheaper than several separate model tags.
- Treat a failed adapter as a failed experiment. The lock and evaluation artifacts are designed to preserve that result rather than overwrite it.

## Publishing trained weights and adapters

A trained adapter can be released, but it is a separate artifact class from source code and requires a separate release gate.

**Default recommendation: publish the adapter, not the base.** A LoRA file is small and refers to a separately licensed base. Publish the adapter file, its `.lock.json`, the exact `expert.json`, the training argv/hyperparameters/seed, data provenance and license, the held-out evaluation record, and a statement that the adapter is intended for the named base revision. Do not commit weights to the Git tree; attach them to a release or host them separately with a SHA-256. The repository's `.gitignore` excludes `*.gguf` and `*.bin` for this reason.

**Check licenses before redistribution.** The base model's license governs derivative adapters and redistribution. Confirm the specific base tag and version, not just the model family, and include the upstream license/NOTICE when required. A dataset's license and the consent basis for its examples matter independently. Never relicense someone else's examples or base weights as MIT merely because the tool source is MIT.

**Weights cannot be text-scrubbed.** Removing an email from a README does not remove memorized strings from adapter matrices. Training on data that already contained personal data, credentials, or copyrighted text can encode those patterns; post-hoc "desensitization" of weights is not a reliable fix. Prefer:

1. synthetic, owned, or explicitly licensed examples with personal data removed before training;
2. attention-only LoRA with a small rank, not embedding/output layers, when appropriate;
3. a data audit of the exact flattened training file (`train.txt`), not only the source dataset;
4. a release review that searches outputs for canaries and tests extraction prompts against both base and adapter;
5. a clear statement of what was checked. Do not claim a weight is "PII-free" based only on a hash or filename.

**Suggested adapter package contents:**

```text
adapter-name/
  adapter.gguf                 # attached outside the Git tree, or via release asset
  adapter.gguf.lock.json
  expert.json                  # exact callable prompt/schema contract
  training-manifest.json       # hyperparameters, seed, base fingerprint, argv shape
  data-provenance.md           # source, license, allowed use, cleaning method
  evaluation.json              # held-out results; state model/runtime and seed
  NOTICE.md                    # base/model/data licenses and limitations
```

No trained weights are committed to this repository. A real PEFT LoRA adapter was trained locally for the synthetic support-code task; the adapter bytes remain in the ignored local workspace and are identified by SHA-256 in the published reproducible evidence. Its prompt-only versus adapted evaluation is in [EVALUATION.md](EVALUATION.md). Publishing an adapter artifact is still a separate gate: base/data license review, data audit, lock/digest, held-out comparison, and an explicit decision that the weight itself may be redistributed. Do not treat this section or the lock command as approval to publish weights.
