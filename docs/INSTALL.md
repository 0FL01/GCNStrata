# Build and prepare on gfx906

The maintained inference target is Linux with a gfx906-capable ROCm/HIP stack. Use Python 3.10+, Git, a C++20 compiler, CMake 3.24+, a build tool, and the libraries for the selected target. The existing lab and weights are already provisioned; cleanup does not reinstall them.

## Standalone Nemo (D10–D13)

Use the [GPU build](../README.md#standalone-nemo-build) for `strata-nemo` and Pixtral. The standalone GPU build links a static Rust tokenizer bridge (Rust 2024, tested with 1.93, C compiler, pinned `src/nemo/engram_bridge/Cargo.lock`). Use `cargo vendor --locked` plus a Cargo source replacement for disconnected builds. The amude builder uses `~/strata-rd/cache/deps/rust193/{bin,lib,home,vendor}` (`home/config.toml` points to the vendored sources); no Rust toolchain is needed by the service. The standalone build skips GGML; the GPU vision adapter needs rocBLAS. Add `-DSTRATA_NEMO_PROBES=ON` for the HIP oracle executables. For host tests without ROCm use a separate directory:

```sh
cmake -S . -B build-nemo-host -DSTRATA_NEMO_ONLY=ON -DSTRATA_BUILD_TESTS=ON
cmake --build build-nemo-host --parallel 2
ctest --test-dir build-nemo-host --output-on-failure
```

For the D13 H5MX1 text server use the matching adapter and engine, original
read-only H5 GGUF, explicit `profile=off`, `decode_plan=mi50` and
`ram_cache_mib=32768`. The MI50 plan checks the model hash and repacks the
experts during startup. No conversion step or second GGUF is needed. Allow at
least 1 GiB memlock for the embedding table. Check `weight_layout=h5mx1` in
`/health`; an older D12 engine also reports `mi50` but lacks that layout.

`python3 -m serve.nemo --config /models/d13/mi50.json` requires the engine
at **`/qualified-strata`**. Bind-mount the `strata-nemo` executable there;
changing `exe` in this JSON to point at a build directory is not supported.
Use `--config` alone and supply one key via `STRATA_API_KEY`. The public
text configuration omits Pixtral; Vision also needs Python 3.11+ for
`hashlib.file_digest`.

Install Python `regex` and the system `libxxhash.so.0` in the serving runtime.
The [RAM cache](../src/nemo/ram_cache.hpp) loads XXH3 **dynamically**, so the
build can pass even if the server would fail before `READY`. Check in that
same environment:

```sh
python3 -c 'import ctypes, regex; ctypes.CDLL("libxxhash.so.0").XXH3_64bits'
```

For amude use `tools/lab/push-build NAME` or `tools/lab/push-build NAME --probes` with the matching installed [builder](../tools/lab/nemo-build). See the [D10 goal](goals/2026-12-20-nemo-d10.md), [ledger](goals/ledger.md), [Nemo API](../serve/nemo/README.md) and [deployment checks](OPERATIONS.md). A lab build does not replace the selected service.

## Swift compatibility build

Use matching rocBLAS/hipBLAS and the pinned GGML source for Swift.

```sh
cmake -S . -B build-gfx906 \
  -DSTRATA_HIP_GFX906=ON \
  -DCMAKE_HIP_ARCHITECTURES=gfx906 \
  -DSTRATA_NATIVE_EXPERTS=ON \
  -DSTRATA_GFX906_QWEN4_HC=ON \
  -DCMAKE_BUILD_TYPE=Release
cmake --build build-gfx906 --target strata --parallel 2
```

Use [AMD_HIP](AMD_HIP.md) for the real compiler/library paths and pinned GGML source. Build `strata-poly` explicitly when validating a shared dependency or working on [Inkling](INKLING.md). Do not assume a rebuild reproduces a historical release.

Optional Python environment:

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

`setup.sh` forwards to `setup.py`; it does not install drivers or select production.

## Prepare and launch Swift explicitly

Use [MODELS](MODELS.md) for actual model paths, tensor roles and preparation. Validate an explicit config:

```sh
python3 setup.py validate /absolute/path/candidate.json
python3 -m serve.runtime_config /absolute/path/candidate.json --check-model
```

A separately prepared local API can be launched with:

```sh
python3 serve/server.py --engine strata \
  --config /absolute/path/candidate.json --host 127.0.0.1 --port 8080
```

Use configured API authentication for exposure outside loopback. The installed amude deployment uses [stratactl](OPERATIONS.md); the local development command is not another deployment/promotion controller.

Ordinary Qwen4 serving requires cache6/period16384/conversation-cache0. For the historical cyclic PP4 profile supply `--vision-exe` and `--mmproj` together to setup and preserve the [resident CPU settings](OPERATIONS.md#previous--swift-horizon61-multimodal-rollback). Text-only lab configurations may omit both.

## Validation

Use meaningful [host and runtime checks](TEST_REQUESTS.md). `STRATA_BUILD_TESTS=ON` exposes the retained CMake tests. CPU-only configure/build can test preparation and host code; it does not qualify gfx906 arithmetic.

For `expert_parity` / `pool_test`, generate deterministic fixtures with `tools/make_cpu_expert_fixture.py` in a temporary directory, pass the explicit file, and remove it after the check. Do not assume model-weight fixtures exist in a clean checkout.

The [evidence catalog](EVIDENCE.md) records the cleanup build and test evidence. The [goal](goals/2026-12-09-qwen4-decode-frontier-gfx906.md) separately records completed and pending release gates.

### Compiled Hyperloop (D15 dual candidate)

Default builds do **not** enable recurrence. For this different numerical target use the [aiueo52 checkpoint at `5b5cb14d`](https://huggingface.co/aiueo52/Mistral-5-Nano-hyperburst/tree/5b5cb14daeae3b65f268b19b687066044660c0d8), `hyperloop/loop_bridge.safetensors` (SHA-256 `68bb3af115f267b5b52b15a65757abd4de91806c0d54a1351b192a0be265ef12`) and its top-level `LICENSE.md` in one directory. The [Mistral 5 Ecosystem Open-Weight License](https://huggingface.co/aiueo52/Mistral-5-Nano-hyperburst/blob/5b5cb14daeae3b65f268b19b687066044660c0d8/LICENSE.md) applies to the model. The release executable contains adapter bytes and attribution; it is not a weights-free build. Do not commit the files or executable.

Add `-DSTRATA_NEMO_HYPERLOOP:FILEPATH=/absolute/path/loop_bridge.safetensors` to the standalone Linux HIP configure command. On amude the matching builder takes `tools/lab/push-build NAME --hyperloop` and reads the two files from `~/strata-rd/exp/nemo-d15/scratch/`. Rebuilds require those files; the service does not. This build requires the H5MX1 `off` profile, `mi50` plan and Engram content-v3; no environment switch changes depth. Require `hyperloop=dual`, `bridge_sha256` and the normal Engram identity in readiness and health. A single-pass fallback is a different release, not a server-side override.

The last eight sublayers (MC 38–43) execute twice on GPU3. Histories are independent, including during chunked prefill and RAM restore. This differs from a decoder that overwrites first-pass state with second-pass state for each token. Rebuild caches on changing the target. [Measurements and limitations](https://github.com/0FL01/strata-mi50-lain/tree/667364b/artifacts/nemo-d15-20261225).
