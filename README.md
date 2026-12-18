# GCNStrata

GCNStrata runs **Mistral 5 NemoChonk Nano 95B-A7B** on four 16 GiB AMD Vega20 / gfx906 GPUs. The native text engine keeps routed experts in HBM, supports 350000 tokens including output, and uses the model's MTP head. The goal is lower **time to correct result** on single-stream English reasoning and coding with tools. 200 generated tokens/s remains a research target, not a measured release rate.

Start with [Nemo architecture, gates and results](docs/goals/2026-12-17-nemo-gfx906.md), [HTTP API](serve/nemo/README.md) and [handover](docs/HANDOVER.md). [Swift Qwen4 35B-A3B Horizon61](docs/goals/2026-12-16-flow61.md) is the separate multimodal fallback. Check [deployment and rollback](docs/OPERATIONS.md) against the host; a source revision alone does not identify the running service.

## Build

```sh
cmake -S . -B build-gfx906 \
  -DSTRATA_HIP_GFX906=ON \
  -DCMAKE_HIP_ARCHITECTURES=gfx906 \
  -DSTRATA_BUILD_TESTS=OFF \
  -DCMAKE_BUILD_TYPE=Release
cmake --build build-gfx906 --target strata-nemo --parallel 2
```

A gfx906-capable HIP compiler and matching rocBLAS/hipBLAS libraries must already exist. See [installation](docs/INSTALL.md) and [HIP build details](docs/AMD_HIP.md) for the pinned GGML dependency and actual toolchain. CUDA-shaped `.cu` sources are part of this HIP implementation.

For **Swift**, configure a separate build with `-DSTRATA_NATIVE_EXPERTS=ON -DSTRATA_GFX906_QWEN4_HC=ON` and build `--target strata`. `strata-poly` remains the separate [Inkling engine](docs/INKLING.md). Build it explicitly when working on Inkling or validating a shared dependency; its historical profiles are separate from Qwen4 development.

## Run, qualify and deploy

- [Nemo qualification](docs/goals/2026-12-17-nemo-gfx906.md#qualification-contract): CPU graph, state, speculative execution, real context fill and matched task outcomes.
- [Swift native benchmark](bench/qwen4_decode/README.md): one maintained `profile_native.py` entry point.
- [Real task qualification](tools/agentops/README.md): the permanent harness, unchanged tasks and external oracles.
- [Deployment and recovery](docs/OPERATIONS.md): the existing installed `stratactl` route.
- Swift [runtime configuration](docs/RUNTIME_CONFIGURATION.md) and [prefix-cache regression](docs/PREFIX_CACHE_QUALIFICATION.md): ordinary serving requires working cache6 continuation.

Native arithmetic changes are allowed. Keep warm continuation and preserve Swift’s resident CPU Vision and original IQ4_NL Engram for rollback. Own numerical/state correctness and real task quality remain required; see [AGENTS.md](AGENTS.md).

## Reference

[Architecture](docs/DETAILS.md), [model preparation](docs/MODELS.md), [quantization](docs/QUANTS.md), [multi-GPU ownership](docs/MULTI_GPU.md), [research evidence](docs/RESEARCH_RUNS.md), [decision ledger](docs/goals/ledger.md).

Significant historical code and measurements are preserved in Git history and [the evidence catalog](docs/EVIDENCE.md). The active tree is not an archive of old campaigns. GCNStrata is an independent fork of [Strata](https://github.com/Niko1221/Strata).
