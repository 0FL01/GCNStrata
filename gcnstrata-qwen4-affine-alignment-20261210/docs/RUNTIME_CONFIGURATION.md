# Runtime configuration

GCNStrata admits gfx906/HIP launch profiles for native Qwen4Exp and Poly
Inkling-2-Mini. `setup.py` prepares and validates explicit configurations;
`serve.runtime_config` is the shared launcher validation and environment resolver.
Target and sidecar metadata are checked by `serve.model_scope` before model load.

Inspect a configuration without launching an engine:

```bash
python3 -m serve.runtime_config /path/to/config.json --check-model
```

The receipt contains resolved launch arguments, the retained engine identity,
device visibility and supplied numeric tuning values with their source. It
excludes inherited secrets and string-valued environment controls. An omitted
tuning value retains its engine default; the receipt does not eagerly call
kernel getters or claim that a requested dispatch was exercised.

Configuration `env` overrides process environment and `gpu` visibility, matching
the original launch precedence. Library directories are prepended only when they
exist. Values are passed as strings without changing presence/empty/zero parsing.
Native and Poly keep their own typed engine options and first-use tuning getters.
Static deterministic qualification may use `--adapt-every 0`; this does not change
the production adaptive default.

Removed controls are listed once in `serve/retired_env.def`, consumed by both C++
startup admission and the Python launcher. Their presence, including an empty or
zero value, gives an actionable error before model/GPU initialization. Remove
them from the launch config rather than relying on a silently ignored setting.
`STRATA_DMA_BATCH` remains live because it also affects host scheduling, although
gfx906 copy helpers now use ordered asynchronous copies.

The public hardware backend is `hip`. The existing native session fingerprint
still uses `cuda`; Poly uses `hip`. These identifiers and the ordered arithmetic
switches, including zero fields, remain unchanged. Configuration normalization
does not rewrite user SAVE files or model-role fingerprints.

The native CUDA-driver VMM implementation never allocated memory on gfx906.
Its `--kv-grow`, `--no-kv-grow`, `--vram-elastic`, `--vram-segment-mib` and
`STRATA_KV_GROW*` controls are removed together with the caller graph. Native
configs must remove `vram_elastic` and `vram_segment_mib`. Inkling keeps its own
dynamic KV and live cache resize protocol; it needs none of those native flags.
CPU vision may still use `vision.elastic: true` for either retained family.
GPU elastic vision requires Inkling's live cache resize capability.

The old Windows `hip_ordinal` override is rejected. Linux configs select the
actual HIP ordinals through `gpu`; the selected order and config environment
precedence remain stable. Vision's established `cuda_device` key also selects a
HIP ordinal. It does not enable an NVIDIA backend.
