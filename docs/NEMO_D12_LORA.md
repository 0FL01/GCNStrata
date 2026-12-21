# D12 lab-only native adapter (frozen H5)

Research branch only. No installation, weight edit, hot reload or adapter server changes. Use only independently authored tasks, our H5 trajectories and verified outcomes of their own work. No donor or external data. The native engine checks layout, **not provenance**: the caller must pin the original H5 GGUF (`c2fd1d7ac804df54ec06fb0dc3c4aa2d73ee53dd14fef1ab7f7447064fd6214d`), ELF and recipe hashes, and privately map each capture to exact input IDs, split, task, run and verified result. Never publish captures or weights. No future labels as inference inputs.

## Launch and factors

Use the existing standalone `strata-nemo MODEL.gguf CONTEXT` under lab control. Leave all four variables unset for default behavior. Optional process environment:

- `NEMO_D12_CAPTURE_DIR=/absolute/private/dir` enables `D12P`; create a fresh trusted 0700 directory beforehand. This does **not** capture ordinary traffic or warmup.
- `NEMO_D12_LORA=/path/to/private/factors.bin` loads once before GPU stage construction. Omit for baseline capture. With a file, `NEMO_D12_SCALE` is a finite FP32 multiplier (default 1; negative allowed, 0 skips correction kernels), and `NEMO_D12_THINK=1` enables lexical gating (unset = unconditional). No implicit alpha/rank. Start a **new process** for any change. Never mix cache state across recipes; diagnostic SW/SL return MISS with factors loaded, including scale zero. D/J remain available in state-test mode.

Linux little-endian, no padding, Python `struct` formats. Both formats use real zero-based `blk.i` IDs: `5 6 7 9 10 11 12 14 15 16 17 19 20 21 22 24 25 26 27 29 30 31 32 34 35 36 38 39`.

| branch | projection | input x | in | out |
|---|---|---|---:|---:|
| 0 | `ffn_down_shexp.weight` | activated shared hidden | 4096 | 3072 |
| 1 | `moe_up_proj.weight` | mixed, normalized routed latent | 768 | 3072 |

Factor file header `<8sI` = `b'D12LORA1'`, record count 1..56. Each record: `<III` = block, branch, rank (1..8), then contiguous row-major little-endian FP32 `A[rank,in]`, `B[3072,rank]`. Any order, one per selected pair. No other bytes. Bad topology, duplicates, nonfinite factors, truncation or trailing bytes fail startup. Require private, trusted local factor files.

`y = Q8I(W,x) + scale * B @ (A @ x)` on enabled rows **before** combining the two branches. FP32 x, not the internally quantized Q8I operand. Separate per-writer scratch and two ordered kernels on that projection's stream, including the route fork before its completion event. No MTP adapter. This is not numerically identical to a static requantized merge. Large finite gains or factors may still overflow; calibrate small. No speed claim.

THINK uses the last Tekken special ID (`<1000`) up to and **including** this input row. Only `[THINK]` (looked up in GGUF) enables; any other special ID disables, including `[/THINK]`, tools and EOS. No control yet = off. Thus the opening row affects the first predicted reasoning token, not the decision to enter THINK. A close/tool marker can itself be predicted under steering; earlier effects can persist. This is a lexical rule, not a parser. Bulk derives a causal mask per chunk; decode reconstructs from committed tokens plus the current branch's IDs, including sibling/restart. No mutable phase to snapshot. Reverse scans may cost more on long spans.

## Capture protocol

Use the native line pipe, not HTTP. Wait for `READY`. For each capture:

1. Send `R\n`, require `OK` (cold reset; for text use a process without visual bindings).
2. Send `D12P TAG POS ID0 ID1 ... IDn\n` instead of `P`. TAG is 1..64 decimal digits (preserved verbatim); POS is a zero-based absolute **input** index including any BOS, `0 <= POS <= n`. Supply actual token IDs, no count field. For next-token prediction at k use POS=k−1. Use a new TAG every time.
3. For each `MORE length` send `C\n`. Only consume `DIR/TAG.bin` after `OK 0`. `X` or `R` cancels pending capture. Invalid capture, reused prefix, nonfinite sample, file collision or I/O failure can terminate the child. Discard files without a successful acknowledgement; creation is exclusive mode 0600, not crash-atomic. Repeated captures can share the same process after reset.

Activation file `<8sII` = `b'D12ACT01'`, POS, 56. Then in ascending `(block,branch)` order: `<IIIfff` = block, branch, in, mean(y), RMS(y), max(abs(y)), followed by `in` little-endian FP32 values of x. Statistics span 3072 raw branch outputs, **before** this writer's correction/add/residual; earlier adapted blocks can change x. For original H5 training leave factors unset. Check exact length 546128 bytes, all keys, index, dimensions and finite values. Capture synchronizes streams; exclude from speed trials.

## Checks still required

Standalone host smoke: compile `g++ -std=c++17 tests/nemo_d12.cpp -o /absolute/path/test` and run the binary from an empty private scratch directory (writes synthetic fixtures). On four gfx906 build and check baseline vs disabled/scale zero, shared/routed/both including rank 1 and 8, nonzero response, captured input and stats vs independent projection checks. Match cold bulk vs `NEMO_MICRO=1` including chunk boundaries and `[THINK]`/tool transitions; compare target-only and Pipe3 verified IDs and committed target digests, own D/J replay, misses, sibling recovery, STOP, rewind and RAM restore. Check HBM, launch/reclaim, timing and verified task outcomes separately. Do not treat host checks as GPU qualification.
