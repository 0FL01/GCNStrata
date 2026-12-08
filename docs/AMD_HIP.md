# gfx906 HIP build

GCNStrata's maintained GPU target is **gfx906**, the wave64 Vega 20 ISA. The product path is selected by `STRATA_HIP_GFX906=ON`; the inherited wave32 backend and other hardware families are outside scope.

## Source and dependency graph

The gfx906 switch compiles CUDA-shaped `.cu` sources as HIP and places `include/strata/platform/hip_compat/` first on the relevant include paths. CUDA runtime/BLAS names map to HIP/hipBLAS. These names are part of the retained source graph; renaming or deleting them by keyword breaks the product.

Both engines require native expert support. GGML CPU code, quantization definitions and selected HIP MMQ instances come from pinned llama.cpp commit `3cf03257f219afbe7334045ff7c6a06ac68c627d`. CMake fetches that commit when `STRATA_GGML_DIR` is empty. To reuse an already materialized dependency, pass its checkout explicitly:

```sh
cmake -S . -B build-gfx906 \
  -DSTRATA_HIP_GFX906=ON \
  -DCMAKE_HIP_ARCHITECTURES=gfx906 \
  -DSTRATA_NATIVE_EXPERTS=ON \
  -DSTRATA_GGML_DIR=/absolute/path/llama.cpp \
  -DCMAKE_BUILD_TYPE=Release
cmake --build build-gfx906 --target strata strata-poly --parallel 2
```

Verify the dependency commit when supplying a local checkout. The source pin is also relevant to GGUF Python utilities and the optional vision project. For Python preparation tools, set `STRATA_GGUF_PY` to that checkout's `gguf-py` directory when it is outside `third_party/llama.cpp`.

## Toolchain binding

The maintained deployment observed on 2026-12-08 used HIP `7.14.60850`, AMD clang `23.0.0git` and GNU C++ `13.3.0` on Ubuntu 24.04. The LLVM source identity was `46fcb339fb61119b337f973c7ca9e710a319fdd0`, patched as `440716f8b87be9d8e20ed910e10e5b6d14d57cf6`. These identify a community gfx906 toolchain, not a promise that an arbitrary ROCm installation has the required device libraries.

A matching compiler was found in the immutable public SDK image:

```text
mixa3607/rocm-gfx906@sha256:2dfc7673bc16a68ad1b3b72d4e9ec9304f335f8a41c037143e58f1541538b3ae
```

Its compiler path is `/opt/rocm/core-7.14/lib/llvm/bin/clang++`. The SDK needs a host C++ compiler and build tools. A separate CPU-only configure and link of both engines using that SDK and GNU C++ `13.3.0-6ubuntu2~24.04.1` succeeded. The essential configure arguments were:

```sh
cmake -S . -B build-gfx906 \
  -DSTRATA_HIP_GFX906=ON \
  -DCMAKE_HIP_ARCHITECTURES=gfx906 \
  -DSTRATA_NATIVE_EXPERTS=ON \
  -DSTRATA_GGML_DIR=/absolute/path/llama.cpp \
  -DCMAKE_PREFIX_PATH=/opt/rocm \
  -DCMAKE_HIP_COMPILER=/opt/rocm/core-7.14/lib/llvm/bin/clang++ \
  -DCMAKE_CXX_COMPILER=/usr/bin/g++ \
  -DCMAKE_EXPORT_COMPILE_COMMANDS=ON
```

That build used CMake 4.5.1 and Ninja 1.13.2, whereas the observed deployment image supplied CMake 4.4.3. It proves source/build closure for the tested candidate, not byte identity with the deployed ELF or GPU parity.

Paths are specific to that SDK. A different layout requires the corresponding real compiler/library paths, not an ISA override that disguises another device. Record the image digest, compiler versions, CMake cache, dependency commit, link graph and resulting ELF hashes together. Matching the compiler alone does not establish equivalent library behavior or kernel arithmetic.

## Building on a different CPU

Device ISA and host CPU ISA are separate bindings. The observed gfx906 host has a Haswell Xeon E5-2698B v3 with AVX2, FMA, F16C and BMI2, but no AVX-512. A build on a newer CPU must not copy that machine's `-march=native` feature selection into the deployment artifact. For the nc-lab → gfx906 host route, use a fresh build directory and the portable AVX2 configuration:

```sh
-DSTRATA_PORTABLE=ON \
-DGGML_AVX_VNNI=OFF \
-DGGML_AVX512=OFF \
-DGGML_AVX512_VBMI=OFF \
-DGGML_AVX512_VNNI=OFF \
-DGGML_AVX512_BF16=OFF \
-DGGML_AMX_TILE=OFF \
-DGGML_AMX_INT8=OFF \
-DGGML_AMX_BF16=OFF
```

These are additional CMake arguments, not a standalone shell command. Inspect the resolved compile commands for both engines and the GGML CPU objects. A cached feature flag or an empty release optimization setting can survive reconfiguration; matching command-line requests alone does not prove a matched pair. Build baseline and candidate with the same resolved CPU ISA and release flags, then bind their complete ELF/library closure. This portable pair is distinct from the historical deployment's host-native build.

## Feature flags and qualification

Use the flags required by the selected profile, such as its native quantization MMQ instances or explicit HC probes. A build option only compiles a capability; runtime admission and actual dispatch determine whether it executes. The [HC experiment guide](EXPERIMENTAL_GFX906_PREFILL.md) describes its guards, resource accounting and exactness requirements. Active [goals](goals/README.md) and [ledger](goals/ledger.md) take precedence over a historical benchmark recipe when determining an experiment's current status.

Compile and link on a separate CPU machine when possible. A container without GPU devices is useful for dependency closure, but it does not prove execution on gfx906. Before device tests, bind the actual GPUs and topology, ROCm libraries, source/ELF, model tensor formats, tokenizer, resolved configuration and session policy. Compare actual routes and exact outputs under the affected conditions.

The [operations guide](OPERATIONS.md) describes existing hardware guards. Do not run probes or memory pressure beside active inference without the admitted safe mode. A loaded production engine and a momentary zero request count do not grant an experimental lease.

## Previous documentation

The [pre-cleanup guide](https://github.com/0FL01/GCNStrata/blob/3741f9681180e6f0061455b13ca86671a48146e5/docs/AMD_HIP.md) is retained in Git history. Its platform recipes, defaults and benchmark results describe that source revision and their original measurement conditions.
