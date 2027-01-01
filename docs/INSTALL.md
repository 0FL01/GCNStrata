# Build and prepare on gfx906

Lab builds require the system `b3sum` on both controller and builder (all available threads via `--num-threads 0`). Install the matching `tools/lab` scripts together. `BUILD.json` adds `source_diff_blake3`, `source_tree_blake3`, `elf_blake3` and `pixtral_blake3`; `nemo-build/2` retains its independent SHA-256 fields for existing release and GC checks. BLAKE3 values cannot be compared to historical SHA-256 pins.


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

### Compiled Hyperloop Lite (D15 single-pass candidate)

Lite predicts a correction to the input of MC block 38 from the three normalized entry streams. It does **not** execute the tail twice. It uses the original 24 residual scales on sublayers 64–71, D14 placement and ordinary single-pass state. Default builds do not enable this target.

Use the [pinned aiueo52 revision](https://huggingface.co/aiueo52/Mistral-5-Nano-hyperburst/tree/5b5cb14daeae3b65f268b19b687066044660c0d8) `hyperloop/loop_bridge.safetensors` (SHA-256 `68bb3af115f267b5b52b15a65757abd4de91806c0d54a1351b192a0be265ef12`), its top-level `LICENSE.md`, and the separately fitted `lite1.f32` (`044092a3f0513cc3273f90f59dbb3bfe0941dac749d4783842dad8a0df8c1db8`) in one directory. See the [fit recipe and four-MI50 measurements](https://github.com/0FL01/strata-mi50-lain/tree/667364b/artifacts/nemo-d15-20261225). The model is subject to the [Mistral 5 Ecosystem Open-Weight License](https://huggingface.co/aiueo52/Mistral-5-Nano-hyperburst/blob/5b5cb14daeae3b65f268b19b687066044660c0d8/LICENSE.md); the binary includes weights and the attribution. Never commit model files or built executables.

Add `-DSTRATA_NEMO_HYPERLOOP_LITE:FILEPATH=/absolute/path/loop_bridge.safetensors` to the standalone Linux HIP configure command. On amude use `tools/lab/push-build NAME --hyperloop-lite` with the matching builder and the three files under `~/strata-rd/exp/nemo-d15/scratch/`. Rebuilds require those files; service does not. This artifact requires the H5MX1 `off` profile, `mi50` plan and Engram content-v3. Confirm `hyperloop=lite`, `bridge_sha256`, `predictor_sha256` and the Engram identity on the live service. Do not mix histories across graphs or enable via lab environment variables.

### Compiled Bread Commit (D22)

For this distinct H5MX1 Lite graph use `tools/lab/push-build NAME --hyperloop-lite --bread-commit` on the controller. In addition to Lite, the build host needs [Breadchonk Nano v5](https://huggingface.co/chleba/breadchonk-nano-95b-lora/tree/0dd2afa925376799f497b99cfb565390240125ff) `adapter_model.safetensors` and `LICENSE.md` in `~/strata-rd/exp/nemo-d22/scratch/bread1/` (pinned). For a clean standalone HIP configure supply `-Dbread:PATH=/absolute/directory` alongside Lite. The build [checks and embeds both files](../tools/lab/embed-bread.py); 2026 - Mistral, see accompanying license. Keep weights and executables out of Git. No service flags. The live ELF, not `profile=off` or Lite metadata alone, distinguishes D22. Reuse state only within this binary.

The first complete tool result arms the graph. The 257th ordinary payload in a subsequent uninterrupted thought activates the rank-64 DSA and shared-expert corrections for the rest of that lineage. Rewinding before the trigger undoes it. It does not force any token, add positions, change sampling or shorten MAX.

### Compiled working memory (D25 RC4)

Build from a clean tree with `tools/lab/push-build NAME --hyperloop-lite --bread-commit --memory23`. In addition to D22 inputs the build host needs Python with NumPy and the private arrays `store1.npz` and `select2.npz` in `~/strata-rd/exp/nemo-d25/evidence/heads25/` (or specify `-Dmemory23:PATH=/absolute/directory` at configure time). Use the D25 writer and unchanged D23 RC2 selector, not pilot or earlier writer arrays. [The generator](../tools/lab/memory23.py) verifies both pins on private snapshots before conversion. Keep the arrays, generated include and ELF private. There are no additional mounted model files, global memory store or model-side tools. Install the matching server and ELF as one release. Preserve the complete D24 S1R as a separate rollback.

### Compiled R1P (D26)

For this successor use `tools/lab/push-build NAME --hyperloop-lite --bread-commit --memory23 --r1p` in a clean release tree. `-DSTRATA_NEMO_R1P=ON` requires the D25 build chain above. It needs no new adapter, template, agent, or server flag. The build switch is **off** by default. Check the installed ELF against the qualified receipt; the M31 handshake, model name and JSON alone cannot identify R1P. Do not mix RAM, disk prefixes or native checkpoint states between targets.

On eligible positions the regular 16/17/19 routed expert branches are evaluated a second time using the block 19 attention write. The target receives all three weighted differences, not three more sequence positions. This is not a full repeated block group: no second GDP or DSA history, no new attention computation and no forced THINK close. Bread's Commit latch is permanent for the prefix, but R1P additionally requires a **current** thought longer than 256 interior IDs. Reopening starts a new age. Each Swarm lane, speculative branch and resumed prefix carries its own cursor. Use non-deferred Pipe3 on Solo tool histories, preserving the direct-text Helix path, and the same three independent slots as D25. See [R1 evidence and limits](goals/ledger.md#h-nemo-d26-depth).
