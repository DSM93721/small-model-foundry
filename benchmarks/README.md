# Recorded evidence

- [`qwen2.5-0.5b-llamacpp-b13368.json`](qwen2.5-0.5b-llamacpp-b13368.json): prompt-expert routing smoke evaluation on 12 synthetic tasks. This measures the calling contract and a weak 0.5B baseline; it does not test LoRA.
- [`support-code-peft-qwen2.5-0.5b.json`](support-code-peft-qwen2.5-0.5b.json): real CPU PEFT LoRA training on the synthetic support-code task, with prompt-only versus adapted held-out results, hashes, hyperparameters, loss curve, and per-case generations. Adapter weights are not included.

Both files are observations from the recorded runs, not general model-quality claims. Methods, limitations, and reproduction commands are in [Evaluation](../docs/EVALUATION.md) and [Training](../docs/TRAINING.md).
