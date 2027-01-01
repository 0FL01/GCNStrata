# GCNStrata

GCNStrata runs **Mistral 5 NemoChonk Nano 95B-A7B** on four AMD Instinct MI50 GPUs (16 GiB each, Vega20 / gfx906). The native engine keeps routed experts in HBM, supports 500000 tokens including output, and uses the model's MTP head. The goal is lower **time to correct result** on single-stream English reasoning and coding with tools. 200 generated tokens/s remains a research target, not a measured release rate.

Start with [Nemo architecture, gates and results](docs/goals/2026-12-17-nemo-gfx906.md), [HTTP API](serve/nemo/README.md), [D10 graph and qualification](docs/goals/2026-12-20-nemo-d10.md) and [decision ledger](docs/goals/ledger.md). [Swift Qwen4 35B-A3B Horizon61](docs/goals/2026-12-16-flow61.md) is the separate multimodal fallback. Check [deployment and rollback](docs/OPERATIONS.md) against the host; a source revision alone does not identify the running service.

**amude snapshot, 2027-01-01 13:53 UTC:** [D26 R1P VIS1](docs/OPERATIONS.md#current-production), one H5MX1 engine, up to three independent 500K contexts. [Full expert revision](docs/INSTALL.md#compiled-r1p-d26) on long post-tool reasoning, not a second model or hidden token stream. On [four paired OpenCode Solo MAX runs](https://github.com/0FL01/strata-mi50-lain/blob/bad6ce8616fe4596a8e29681eed457ce21025695/artifacts/nemo-d26-20261231/README.md#rc1-solo-transfer), both versions solved 4/4 functionally; −8.25% generation vs D25 but +1.35% elapsed. [Separate cloud comparison](https://github.com/0FL01/strata-mi50-lain/blob/bad6ce8616fe4596a8e29681eed457ce21025695/artifacts/nemo-d26-20261231/README.md#opencode-vs-cloud-six-deliveries-each). VIS1 preserves the [unchanged prefix across image reads](https://github.com/0FL01/strata-mi50-lain/blob/d9d299e84938aa7c93384ea7c4d990e65d71b13b/artifacts/nemo-d26-20261231/vision/README.md); RC1 retained for rollback.

**D19 baseline:** [Zenith](docs/OPERATIONS.md#previous--d19), H5MX1 ordered DSA, Hyperloop Lite V1, Engram L1 V3 `content-v3`, `profile=off`, MI50, 500K, MTP, 32768 MiB RAM cache, Pixtral GPU. On paired MAX `min_p=0.005` continuous THINK at 36,997 + 4,096: [156.03→182.27 IDs/s vs D18](https://github.com/0FL01/strata-mi50-lain/blob/2204b0367c73a6b3458c7ac21b8528cda39d8212/artifacts/nemo-d19-20261227/README.md), identical target IDs and committed D/J. The filtered drafter changes acceptance. Matched OpenCode replay saved 14.66% of native time, not necessarily the same fraction of live task time.

## NemoChonk Nano H5 on 4× MI50

[D15 single-pass tail](https://github.com/0FL01/strata-mi50-lain/blob/6e27cf63ed2731b449af1edf8a124f89217c7ded/artifacts/nemo-d15-20261225/README.md#release-target-common-nemo-cutoff-same-native-binary): installed Solo MAX Schedule delivered in 487.36 vs 622.45 s on D14. The explicit `min_p=0` 4999+1024 production probe slowed from 175.42 to 170.92 IDs/s. Different responses; this is not evidence of faster kernels or a universal task speedup.

[D13 → D14 adaptive speculation](https://github.com/0FL01/strata-mi50-lain/blob/8ed3722403cfe02ba830e3014ebfd5dbcd5e0725/artifacts/nemo-d14-20261225/README.md): both engines use Engram. Identical MAX responses at 4999 input and 1024 generated tokens: **171.63 → 175.94 IDs/s** on the deployed builds. The two free OpenCode Solo projects passed on both versions but total client time rose 7.2% on different histories. No general TTCR gain established.

[D12 → D13 H5MX1](https://github.com/0FL01/strata-mi50-lain/blob/master/artifacts/nemo-d13-20261222/README.md): 2787 MiB less HBM across four cards with the same GGUF. On matched MAX continuations, 170.72 → 171.82 IDs/s at 8192 inputs and 145.35 → 145.52 at 90112. A trace of 14 short edits (+16…192 tokens) took 17.5% less time. These are native measurements, not end-to-end speedups.

[D10 → D12 MI50](https://github.com/0FL01/strata-mi50-lain/blob/master/artifacts/nemo-d12-20261221/mi50.md): fixed MAX engineering continuation, 1024 identical generated IDs per run, mirrored order on each prefix. At 8192 inputs **164.33 → 171.21 IDs/s**, at 90112 **139.03 → 145.26 IDs/s**. These rates are not agent task speedups. No changes to H5; steering was not released.

Matched [D10 qualification](https://github.com/0FL01/strata-mi50-lain/tree/master/artifacts/nemo-d10-20261220) on the same [Heretic H5 GGUF](https://huggingface.co/MECHUK/NemoChonk-Nano-95B-A7B-Heretic-MC-GGUF/tree/29db24ebfc99ca927131ba735ce90a95f9596bdf) (`c2fd1d7a…`). D10 specializes D9's production graph. The goal here is **equivalent execution**, not a performance record. See [lab instructions](tools/nemo_bench/README.md) for H5: the native bench default is still the original MC.

| Workload | D9 `4a228342` | D10 `e1125bf6` |
| --- | ---: | ---: |
| Cold prefill 8,192 / 16,384 (tok/s) | 1967.53 / 1955.94 | 1973.35 / 1959.14 |
| Native API sampling, 12,288 generated IDs (tok/s) | 162.64 | 163.29 |
| Short decode accepted / verified drafts | 6940 / 12276 | 6940 / 12276 |
| 349,488 + 512, fixed decode (tok/s) | 162.39 | 162.05 |
| Live AgentOps solved, low / max (24 each) | 23 / 17 | 23 / 18 |
| Joint TTCR, 40 solved by both (s) | 1450.60 | 1443.32 |

The extra live solve followed different timestamps in a tool reply. Five pairs had changed inputs, including that one. Neither the solve nor these small differences establish an engine gain. Count failures separately from time on joint successes. [Earlier D5h measurements](https://github.com/0FL01/strata-mi50-lain/tree/3afb1af6a30ea7427a1392824442b51e9b4af93a/artifacts/nemo-d5h-20261219) used different weights and workloads.

## Other model paths

- **Qwen 4-35B A3B (Swift Horizon61):** separate multimodal fallback; see the [native decode benchmarks](bench/qwen4_decode/README.md).
- **Qwen3.8-Flash-Next:** see [model preparation](docs/MODELS.md) and the [research evidence catalog](docs/EVIDENCE.md) for historical results.
- **Inkling-2-Mini:** separate [`strata-poly` engine and profiles](docs/INKLING.md). Its results are not part of the NemoChonk table.

## Standalone Nemo build

```sh
cmake -S . -B build-gfx906 \
  -DSTRATA_NEMO_ONLY=ON -DSTRATA_NEMO_PIXTRAL=ON \
  -DSTRATA_HIP_GFX906=ON \
  -DCMAKE_HIP_ARCHITECTURES=gfx906 \
  -DSTRATA_BUILD_TESTS=OFF \
  -DCMAKE_BUILD_TYPE=Release
cmake --build build-gfx906 --parallel 2
```

This builds `strata-nemo` and `pixtral.so` with gfx906 HIP and rocBLAS, without GGML. See [installation](docs/INSTALL.md) for host tests and optional probes, and [HIP build details](docs/AMD_HIP.md) for the compatibility build.

For **Swift**, configure a separate build with `-DSTRATA_NEMO_ONLY=OFF -DSTRATA_HIP_GFX906=ON -DSTRATA_NATIVE_EXPERTS=ON -DSTRATA_GFX906_QWEN4_HC=ON` and build `--target strata`. `strata-poly` remains the separate [Inkling engine](docs/INKLING.md). Build it explicitly when working on Inkling or validating a shared dependency; its historical profiles are separate from Qwen4 development.

## Run, qualify and deploy

- [Nemo qualification](docs/goals/2026-12-17-nemo-gfx906.md#qualification-contract): CPU graph, state, speculative execution, real context fill and matched task outcomes.
- [Swift native benchmark](bench/qwen4_decode/README.md): one maintained `profile_native.py` entry point.
- [Real task qualification](tools/agentops/README.md): the permanent harness, unchanged tasks and external oracles.
- [Deployment and recovery](docs/OPERATIONS.md): the existing installed `stratactl` route.
- Swift [runtime configuration](docs/RUNTIME_CONFIGURATION.md) and [prefix-cache regression](docs/PREFIX_CACHE_QUALIFICATION.md): ordinary serving requires working cache6 continuation.

D10 preserves D9 arithmetic; separate numerical-target research may change it. Keep warm continuation and preserve Swift’s resident CPU Vision and original IQ4_NL Engram for rollback. Own numerical/state correctness and real task quality remain required; see [AGENTS.md](AGENTS.md).

## Reference

[Architecture](docs/DETAILS.md), [model preparation](docs/MODELS.md), [quantization](docs/QUANTS.md), [multi-GPU ownership](docs/MULTI_GPU.md), [research evidence](docs/RESEARCH_RUNS.md), [decision ledger](docs/goals/ledger.md).

Significant historical code and measurements are preserved in Git history and [the evidence catalog](docs/EVIDENCE.md). The active tree is not an archive of old campaigns. GCNStrata is an independent fork of [Strata](https://github.com/Niko1221/Strata).
