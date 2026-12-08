# OrcaRouter Qwen4Exp derivatives

A compatible OrcaRouter Qwen3.8-Flash-Next derivative belongs to the Qwen4Exp family. Admit the actual GGUF target and every required sidecar through [model preparation](MODELS.md); do not infer compatibility from a repository or filename alone.

Ordinary quantization can compress small hyper-connection, attention and PLE projections that a native pack reads as BF16. `tools/iq_pack.py --compat-bf16` dequantizes the supported projections and rounds them to BF16, recording conversions in `compat-bf16.json`. That conversion does not recover the original checkpoint's precision or quality. Keep the original expert and PLE payload identities separately from the generated dense pack.

```sh
python3 tools/iq_pack.py \
  --gguf /absolute/path/Qwen-first-shard.gguf \
  --out /absolute/path/qwen-pack --compat-bf16
```

Use the model's own tokenizer. Keep complete shard filenames together; per-role expert tensors can cross shard boundaries. Python preparation uses the pinned dependency's `gguf-py` (`STRATA_GGUF_PY` when outside the standard location). See [AMD_HIP](AMD_HIP.md) for the source dependency and gfx906 build.

MTP weights, draft vocabulary and runtime preparation are separate assets. Pair them explicitly and measure draft acceptance on the target derivative. The target's family membership does not establish a qualified quantization, placement or speculative profile. Use [QUANTS](QUANTS.md) and [RESEARCH_RUNS](RESEARCH_RUNS.md) for the required evidence.

## Historical record

The [original profile and measurements](https://github.com/0FL01/GCNStrata/blob/3741f9681180e6f0061455b13ca86671a48146e5/docs/ORCA.md) remain pinned in Git history. Their installer menus, other-hardware recipes and numerical results describe that revision, not the current gfx906 deployment.
