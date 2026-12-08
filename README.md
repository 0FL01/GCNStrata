# GCNStrata

GCNStrata is an inference engine for **AMD gfx906 / Vega 20**. It specializes in **Qwen4Exp** (`qwen4exp`, including Qwen3.8-Flash-Next and compatible derivatives) and **Inkling-2-Mini** (`inkling2` and its compatible loop variant). It is an independent fork of [Strata](https://github.com/Niko1221/Strata).

The maintained qualification system has four 16 GiB gfx906 GPUs, a Xeon E5-2698B v3 and about 121 GiB usable RAM, running Linux and a gfx906-capable ROCm/HIP stack. A different board, memory capacity, GPU count or library build needs its own qualification. Other GPU architectures and model families are outside the product scope.

## Engines

**Qwen4Exp uses `strata`.** Its retained paths include native mixed-quantization experts, CPU expert fallback, W2 prefill, MTP, GDN, QSA, hyper-connections, PLE/N-gram access, Stock T1 and useful Loop research paths. Layer partitioning and pipeline windows distribute work across the selected gfx906 devices.

**Inkling-2-Mini uses `strata-poly`.** Its retained paths include native DFlash2, resident experts, TP2 and DualTP, distributed output projection, attention helpers, speculative verification, session restore and their required fallback paths. Optional CPU vision encoders are sidecars for either family; they are not additional target model families.

CUDA-shaped source files, APIs and build targets are part of the gfx906 implementation. `STRATA_HIP_GFX906=ON` compiles them through the wave64 HIP compatibility layer. Do not remove a source because its name contains `cuda`.

## Build and configure

Use the explicit Linux source-build instructions in [INSTALL](docs/INSTALL.md) and [AMD/HIP](docs/AMD_HIP.md). The essential product configuration is:

```sh
cmake -S . -B build-gfx906 \
  -DSTRATA_HIP_GFX906=ON \
  -DCMAKE_HIP_ARCHITECTURES=gfx906 \
  -DSTRATA_NATIVE_EXPERTS=ON \
  -DCMAKE_BUILD_TYPE=Release
cmake --build build-gfx906 --target strata strata-poly --parallel 2
```

A usable gfx906 HIP compiler and matching rocBLAS/hipBLAS libraries must already be available. The [build guide](docs/AMD_HIP.md) explains toolchain paths, pinned GGML sources and the distinction between compiling and qualifying an executable.

`setup.py` prepares and validates explicit configurations. It does not choose a deployment, install a GPU stack, download a guessed model, or start a service. See [model preparation](docs/MODELS.md). For an existing supported configuration:

```sh
python3 setup.py migrate /absolute/path/current.json \
  --output /absolute/path/candidate.json
python3 setup.py validate /absolute/path/candidate.json
```

Migration preserves the arguments and environment. Review and qualify the resulting source/ELF/model/profile combination before selecting it. Start a separately prepared local server explicitly:

```sh
python3 serve/server.py --engine strata \
  --config /absolute/path/candidate.json --host 127.0.0.1 --port 8080
```

Use API authentication when exposing the service beyond loopback. Existing installations are managed through their own control plane; this repository's update/build commands do not select or restart them.

## Qualification and current observations

The [operations guide](docs/OPERATIONS.md) separates the observed Qwen Stock T1 R3 deployment from historical Inkling V8 qualification and current source. As observed on 2026-12-08, the selected Qwen configuration also includes a CPU vision sidecar. A source build at current HEAD is not automatically equivalent to either recorded executable.

Measure the workload the change is intended to improve: prompt processing, generation, restore/cache reuse, STOP and client wall time under matched placement and precision. Deterministic raw token IDs, committed state and explicitly defined byte/hash regions are separate correctness obligations. CPU tests and compile/link success establish neither GPU arithmetic parity nor end-to-end speed.

Active [goals](docs/goals/README.md), the [hypothesis ledger](docs/goals/ledger.md), KNOWN PP4, role-view and memory-management research remain part of the development context. Default-off or PARK status alone is not dead-code evidence.

## Documentation

- [Architecture and runtime contracts](docs/DETAILS.md), [how execution works](docs/HOW_IT_WORKS.md).
- [Multi-GPU placement](docs/MULTI_GPU.md), [quantization](docs/QUANTS.md), [session and runtime configuration](docs/RUNTIME_CONFIGURATION.md).
- [Operations and baseline identities](docs/OPERATIONS.md), [troubleshooting](docs/TROUBLESHOOTING.md).
- [Research protocol](docs/RESEARCH_RUNS.md), [test requests](docs/TEST_REQUESTS.md), [reporting measurements](docs/COMMUNITY_BENCHMARKS.md).
- [Historical evidence and exact restoration](docs/EVIDENCE.md).

Historical deploy/benchmark artifacts are indexed by immutable Git blob and SHA-256 rather than copied into an archive directory in the working tree. Current research summaries, manifests, scripts and patches remain available; large raw bundles can be restored on demand.
