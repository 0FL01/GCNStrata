# One-request AgentOps GPU timeline

`trace_native.py` runs one frozen rendered AgentOps input with a bounded128-token
output budget through the selected native binary. It launches the installed
ROCprofv3 wrapper with kernel and memory-copy tracing. Native verifier/decode/split
profilers and capture hooks remain disabled, so the verifier selects its normal
fast paths. SDK interception still adds overhead: timings from this arm are
diagnostic, and speed claims require the paired clean arm.

The caller supplies the **current admitted lease**, production identity, private
corpus and model mounts. The driver neither takes over the GPU queue nor stops,
selects or restores production. It uses the inherited `QWEN4_LAB_NAME` and the
same exact-owner container cleanup as the native qualification reader. No old
HC/64K lease, source, configuration or request pins are embedded here.

## Runtime contract

Supply the current runtime configuration identity independently from the corpus
rendering identity, as in `CANDIDATE_DRIVER.md`. A runtime config change never
relabels the corpus. Select a row whose frozen generated count is at least128;
index 2 of the qualified 28-request corpus satisfies this. The effective native
request uses greedy sampling, seed 1234, checkpoint 0 and the configured pipeline
policy. INFO must retain context 350000, INT8 KV, all 10240 experts resident and
four prefill stages. The driver checks actual output/counts and cold reuse 0.

The only writable host bind is a fresh, private output leaf. Models, selected
ELF, SDK and the launcher/specification are mounted read-only. The launcher
sets umask 022 inside the container so root-created SDK files are readable by
the host owner; the host output directory remains 0700. There is no recursive
ownership change or post-run privileged export.

Before entering the inference executable, the launcher performs a fresh CPU
loader comparison inside the same image and mounts. `ld.so --list` and readelf
do not enter the application or initialize HIP/HSA. All baseline libraries,
including HIP, HSA, COMGR and libc, must preserve resolved path, size and SHA256
when the exact SDK tool/core objects are preloaded. Every SDK file and alias is
checked against the supplied manifest. This is a new comparison on the chosen
ELF, not reuse of an old loader receipt.

The retained v4 dependency-search correction is applied before unmodified
ROCprofv3 appends its own library directory:

```text
/qsa-trace-sdk/lib/rocm_sysdeps/lib:/opt/rocm/lib/rocm_sysdeps/lib:/qsa-trace-sdk/lib
```

If the selected image already has a library search prefix, it is retained and
recorded; the provider comparison must still pass. The runtime image supplies
the existing HIP/HSA/COMGR/libc providers. The manifest identifies only the
installed SDK closure, not copied replacement runtime libraries.

After READY and again after GEN, an owned-container CPU snapshot checks that
the actual native process has the expected argv/environment and all approved
libraries mapped by file identity. Host and container BOOTTIME/MONOTONIC
brackets bind raw trace timestamps to request/frame observations. Request
completion then sends QUIT; successful child exit is required for SDK flush.

## Minimal packet and invocation

Only these repository files are needed on the execution host:

```text
bench/qwen4_decode/trace_native.py
bench/qwen4_decode/trace_loader.py
bench/qwen4_decode/candidate_driver.py
bench/qwen4_decode/capture_export.py
bench/qwen4_decode/profile_native.py
bench/results/2026-12-08-qwen4-prefill-frontier/qualify.py
```

The existing installed closure manifest is
`/home/radneon/strata-rd/qwen4-prefill-frontier-20261208/native64k-loader-v3-20261209/sdk/sdk.private.json`.
Its actual SDK root is the nested `sdk/sdk` directory.
Read and pin the **actual manifest**; its `root` selects the SDK bind. Old
production and lease identities in surrounding retained evidence are not
accepted as identities for this run.

Run inside the current lease, substituting exact existing files and hashes:

```sh
python3 bench/qwen4_decode/trace_native.py \
  --binary "$ELF" --elf-sha256 "$ELF_SHA256" --source-commit "$SOURCE_COMMIT" \
  --config "$RUNTIME_CONFIG" --config-sha256 "$RUNTIME_CONFIG_SHA256" \
  --corpus "$CORPUS" --corpus-sha256 "$CORPUS_SHA256" \
  --render-config-sha256 "$RENDER_CONFIG_SHA256" \
  --sdk-manifest "$SDK_MANIFEST" --sdk-manifest-sha256 "$SDK_MANIFEST_SHA256" \
  --expected-spec 4 --expected-pipeline-windows 0 --expected-drafter mtp \
  --index 2 --cap 128 --mount "$MODEL_ROOT" --out "$FRESH_OUTPUT"
```

For a separately pinned DFlash2 configuration use `--expected-spec 8
--expected-pipeline-windows 0 --expected-drafter dflash2`. Its configuration
must enable `STRATA_DFLASH2` and omit `--mtp`. The tracer does not change or
silently repair the selected configuration.

`trace/loader.private.json` is the fresh provider comparison. The raw SDK JSON,
native log, request result, observed protocol events and clock mapping are
preserved together. `summary.private.json` deliberately reports
`ONE_REQUEST_AND_RAW_TRACE_CAPTURED_SCHEMA_REVIEW_REQUIRED`: inspect actual
dispatch names, all four GPU agents, kernel/copy timestamp coverage and data
loss diagnostics before interpreting the timeline. Compare output IDs and
finish/counts with the corresponding clean128-cap row. These traces do not
establish clean TG, HTTP TTCR, accepted-state parity or architectural speedup.

CPU preparation is checked by `python3 -m unittest discover -s
bench/qwen4_decode -p test_trace_native.py`. Loader and GPU runtime acceptance
remain owner-executed gates; the CPU tests do not claim SDK compatibility.
