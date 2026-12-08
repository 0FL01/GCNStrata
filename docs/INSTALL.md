# Install and configure GCNStrata on gfx906

The product build targets Linux and AMD gfx906. Prepare the machine, build an isolated executable, prepare an explicit model configuration, then qualify that combination. The repository does not auto-install a driver or select a runtime profile. Hardware and model support are described in [README](../README.md).

## Prerequisites

Use Python 3.10 or later, Git, a C++20 compiler, CMake 3.24 or later, a build tool, and a compatible gfx906 ROCm/HIP SDK with hipBLAS/rocBLAS. The actual maintained toolchain and its version caveats are in [AMD_HIP](AMD_HIP.md). Check the physical ISA, accessible devices, topology, RAM, free VRAM and disk against the chosen model/profile; do not infer capacity from an API alias or GGUF filename.

Create a private Python environment if desired:

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

The dependency file is explicit. `setup.sh` only selects the local environment's Python, or `python3`, and forwards arguments to `setup.py`; it does not create an environment or install packages.

## Build

Use a new build directory for a new toolchain or source profile:

```sh
cmake -S . -B build-gfx906 \
  -DSTRATA_HIP_GFX906=ON \
  -DCMAKE_HIP_ARCHITECTURES=gfx906 \
  -DSTRATA_NATIVE_EXPERTS=ON \
  -DCMAKE_BUILD_TYPE=Release
cmake --build build-gfx906 --target strata strata-poly --parallel 2
```

See [the HIP build guide](AMD_HIP.md) for SDK paths and the pinned GGML dependency. Native Qwen uses `strata`; Inkling uses `strata-poly`. Build flags that enable qualified profile features belong in the explicit CMake invocation or its recorded cache. The three essential flags above do not reproduce an existing production build on their own.

CPU-only development builds remain available for host tests and preparation tools. They are not an alternative production GPU backend. For optional CPU vision use the retained `tools/vision` project and its [model guide](MODELS.md); keep the encoder, projector and target identities separate.

## Prepare a model and configuration

Use [MODELS](MODELS.md) for role-aware metadata admission, tokenizer generation, target/drafter pairing and the native pack. Preparation accepts only the two product families; sidecar architectures are admitted in their specific role.

The preparation interface is:

```text
python3 setup.py prepare --family qwen4exp|inkling2 --model GGUF \
  --exe ELF --tokenizer DIR --context TOKENS --output CONFIG [--pack DIR] \
  [--engine-arg=ARG] [--env KEY=VALUE]
python3 setup.py validate CONFIG
python3 setup.py migrate CONFIG --output NEW_CONFIG
python3 setup.py inspect SOURCE [VARIANT]
python3 setup.py tokenizer GGUF --output DIR
```

Pass placement, context, KV precision, speculation and cache settings from the profile you intend to run. Preparation does not guess them from available memory. Migration preserves existing argument/environment values and validates the target's metadata; it does not qualify a new ELF or silently replace a session's semantics. Keep the old configuration while reviewing the new one.

Tokenizer pre-processing names are not model family names. Qwen4Exp may require `qwen35`; Inkling uses `inkling2`. Keep the actual tokenizer asset identities with the weights and profile.

## Start a local server

After validation and qualification, launch explicitly:

```sh
python3 serve/server.py --engine strata \
  --config /absolute/path/qualified.json --host 127.0.0.1 --port 8080
```

The server selects the native or poly executable from the configuration. Validate actual health, loaded model and raw generation/restore behavior. Keep authentication enabled for non-loopback access. [OPERATIONS](OPERATIONS.md) describes the installed four-GPU control plane and the source paths it still consumes.

Historical root `compose.yaml`, `start.sh`, `stop.sh`, Docker entrypoint and deployment generator have been retired from this source tree. They encoded obsolete models and deployment assumptions. Existing external installed copies remain under their own operational control.

## Update source and build

`./update.sh --build-dir build-gfx906 --jobs 2` performs a clean-tree fast-forward update and an explicit gfx906 build of both engines. Additional CMake arguments follow `--`; use `--no-fetch` to build the already selected source. An optional `--config /absolute/path/candidate.json` validates a configuration after the build.

The updater does not rewrite divergent history, install packages, download weights, start a server or change a selected executable. On a shared production machine, even CPU-only compilation requires a safe resource allowance. Prefer a separate build host and use the current lease/guard contract for device qualification.

## Previous documentation

The [pre-cleanup guide](https://github.com/0FL01/GCNStrata/blob/3741f9681180e6f0061455b13ca86671a48146e5/docs/INSTALL.md) is retained in Git history. Its platform recipes, defaults and benchmark results describe that source revision and their original measurement conditions.
