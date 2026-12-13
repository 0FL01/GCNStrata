# GCNStrata

GCNStrata is an inference engine for **AMD Vega20 / gfx906**. Active development targets **Qwen4-35B-A3B text-first inference** on four 16 GiB GPUs, with all 10,240 experts resident, PP4 and 350K context. The objective is **≥200 generated tokens/s single-stream on correctly completed real AgentOps tasks**.

Start with the [execution context](docs/goals/2026-12-09-qwen4-decode-frontier-gfx906.md) and [handover](docs/HANDOVER.md). The [full Swift Q8_0 Direct baseline](docs/goals/2026-12-13-q8-direct.md) targets lower time to correct results on sampled xhigh English reasoning and code. Check [deployment and rollback](docs/OPERATIONS.md) separately: the installed Q8 Direct J24 executable is pinned to `777e72e0`, with Q4 R23 retained for rollback.

## Build

```sh
cmake -S . -B build-gfx906 \
  -DSTRATA_HIP_GFX906=ON \
  -DCMAKE_HIP_ARCHITECTURES=gfx906 \
  -DSTRATA_NATIVE_EXPERTS=ON \
  -DSTRATA_GFX906_QWEN4_HC=ON \
  -DCMAKE_BUILD_TYPE=Release
cmake --build build-gfx906 --target strata --parallel 2
```

A gfx906-capable HIP compiler and matching rocBLAS/hipBLAS libraries must already exist. See [installation](docs/INSTALL.md) and [HIP build details](docs/AMD_HIP.md) for the pinned GGML dependency and actual toolchain. CUDA-shaped `.cu` sources are part of this HIP implementation.

`strata-poly` remains the separate [Inkling engine](docs/INKLING.md). Build it explicitly when working on Inkling or validating a shared dependency; its historical profiles are separate from Qwen4 development.

## Run, qualify and deploy

- [Native benchmark](bench/qwen4_decode/README.md): one maintained `profile_native.py` entry point.
- [Real task qualification](tools/agentops/README.md): the permanent harness, unchanged tasks and external oracles.
- [Deployment and recovery](docs/OPERATIONS.md): the existing installed `stratactl` route.
- [Runtime configuration](docs/RUNTIME_CONFIGURATION.md) and [prefix-cache regression](docs/PREFIX_CACHE_QUALIFICATION.md): ordinary serving requires working cache6 continuation.

Native arithmetic changes are allowed. Keep resident CPU Vision, warm continuation and the original IQ4_NL Engram. Own numerical/state correctness and real task quality remain required; see [AGENTS.md](AGENTS.md).

## Reference

[Architecture](docs/DETAILS.md), [model preparation](docs/MODELS.md), [quantization](docs/QUANTS.md), [multi-GPU ownership](docs/MULTI_GPU.md), [research evidence](docs/RESEARCH_RUNS.md), [decision ledger](docs/goals/ledger.md).

Significant historical code and measurements are preserved in Git history and [the evidence catalog](docs/EVIDENCE.md). The active tree is not an archive of old campaigns. GCNStrata is an independent fork of [Strata](https://github.com/Niko1221/Strata).
