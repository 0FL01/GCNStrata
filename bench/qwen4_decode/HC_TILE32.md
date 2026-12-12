# HC5 Tile32: opt-in PP4 MICRO integration

Base `242def76` (single-group T2 integration on R9 QSA row candidate). Operator-reported actual-frame T2 results for `4de58509`, selected HC5 + separate Q8 vs Tile32: half0 40.63 → 38.21 µs; half1 43.01 → 40.74 µs, both passed. Neighbor neutral, not included. No Mix7 bank or new allocation. This is not a full-model result.

## What runs

`STRATA_HC5_Q8=1` requests every two-row group of the target window on gfx906 Q4 Lite. Ordinary BF16 HC5, fast norm, UPT1, native experts and per-instance HC sync are required. No legacy QFUSE counters. Unchecked cards, failed parity, unsupported group widths and missing destinations keep the ordinary read and separate quantization. No change to drafter or bulk reads.

- The existing per-device `fused_gr_check` exercises standard HC5 and Tile32 with and without a pending write. It reuses the otherwise idle T1 set at T2, launches three times on the same sync words, and compares R, XN, lo, rs, inject, mixed and 4608 Q8 bytes against **both** `native_quantize_q8_1` and `quantize_q8_1_rows`. Only a passing device with HC5 selected can dispatch.
- 194 CTAs of 256 threads: unchanged first 8 norm producers and 66 Down blocks, then 128 Up blocks. Two successive 16-column passes share lo and write disjoint LDS gate tiles. Lanes 0..31 store mixed and quantize with the original XOR tree. No cross-CTA Q8 coordination. HC5 still assumes progress of the low-index producers; the whole grid does not fit (180 resident CTAs at 3 waves/SIMD on 60 CUs). No new wait. Last Up resets after 128 arrivals.
- Attention gets `xq_`. FFN gets `nat_xq_` **before** either existing fork event. Routed and shared gate/up read that immutable image; shared SwiGLU/down still write separate `sh_xq_`. The existing join precedes the next layer's reuse. With `STRATA_SH_STREAM=1`, this removes three input quantizations per layer versus ordinary T2, without serializing the shared branch. No change to router or projection arithmetic.

## Group ownership and marker expectations

Attention `xq_` starts at row zero for each group. FFN `group_xq` starts at `nat_xq_ + tb*2304`, not row zero. The same slice feeds shared gate/up, routed MoE and the fallback quantizer. The existing per-group `post()` joins shared work before another layer can overwrite those rows. MICRO publishes the group only after that post. The HC sync words remain stream-ordered; the fused router word at offset 48 is disjoint. Width three gets no Tile32 destination and uses its original separate quantizers. No new device buffers, waits or launches.

Each record marker counts dispatches for one captured graph on one device, not replays. With MICRO4, ten layers per owner and the shared fork active, **each** of `attn`, `ffn`, `shared_reuse`, `sh_fork` must match the column below. `n3_unfused` counts both HC halves. Nonfinal owners report before returning from the last group handoff.

| T | group widths | n2_groups | each counter | n3_unfused |
|---|---|---:|---:|---:|
| 1 | 1 | 0 | 0 | 0 |
| 2 | 2 | 1 | 10 | 0 |
| 3 | 3 | 0 | 0 | 20 |
| 4 | 2+2 | 2 | 20 | 0 |
| 5 | 3+2 | 1 | 10 | 20 |
| 6 | 2+2+2 | 3 | 30 | 0 |
| 7 | 3+2+2 | 2 | 20 | 20 |
| 8 | 2+2+2+2 | 4 | 40 | 0 |

Operator R9 width counts `[1,46,4,257,3,45,0,79]` imply 1,014 eligible groups out of 1,022 vs 46 previously. This is coverage, not measured speed. T7 needs explicit exercise because the sample contained none. Compare all owners and mixed-group output IDs, committed state and STOP against the disabled arm.

## CPU build on amude

`~/strata-rd/pp10-hcmicro` uses a copy of `../pp10-hc/source` with the updated `src/core/verify.cpp`, `llama` linked to `../pp6/llama` and `../pp6/build.sh`. Rebuild there using `sh build.sh`. Both Release targets built; `strata` SHA256 `c9c6610ea13913cb5b2084616117cc7ec2974b605266c2cdafdb663237560463`, `strata-poly` `7bcac751dccbc26ff68dff24781782b49be35c03d761db1a04891fb9a93c63e9`.

The 9460 bytes of the Tile32 device function in the CMake `fused_gr.cu.o` code object match the tested comparator's `*gfx906.out` function byte-for-byte (SHA256 `b9e39033848aaed588a50f7b09a33d821d0c54773ceca61c97366f6e075001f1`). Metadata: 79 VGPR / 32 SGPR vs 73 / 30 selected, zero private bytes and spills. This verifies the kernel, not the integration or stream ordering on hardware.

## Pending authorized hardware window

Use the existing R9 settings and the **same new ELF** in both arms. Put these strings in the separate lab config JSON `env`, not just the host environment. Keep `STRATA_HC_ONE_UCOL`, `STRATA_HC_SPLIT` and the verifier profiler unset. Change only `STRATA_HC5_Q8` between processes.

```json
{"STRATA_Q4_MICROPIPE":"4","STRATA_GFX906_QSA_ROW":"1","STRATA_SH_STREAM":"1","STRATA_QFUSE":"0","STRATA_QFUSE_HC":"0","STRATA_HC_ONE_UPT":"1","STRATA_HC5_Q8":"1"}
```

Baseline `STRATA_HC5_Q8=0`; candidate `=1`. For a diagnostic graph listing only, add `STRATA_VERIFY_NODES=1` to both. Require `HC5 tile32 T2 parity=PASS` on all devices and `HC5 tile32 record T...` matching the table. Check `gr_one_kernelILi2ELb1ELi1ELb1ELb1E` in the candidate graph (two per layer per eligible group), and QSA row markers in both arms. T1 and T3 must show zero Tile32 dispatches. Check paired output IDs, committed state/STOP and warm reuse separately from timing.

With the exclusive lab lease, [pinned warm inputs](PROFILE_NATIVE.md) for each arm and fresh `$OUT`:

```bash
cd ~/strata-rd/pp10-hcmicro
python3 source/bench/qwen4_decode/profile_native.py \
  --binary "$PWD/build/strata" --elf-sha256 c9c6610ea13913cb5b2084616117cc7ec2974b605266c2cdafdb663237560463 \
  --source-commit "$SOURCE_COMMIT" --config "$CONFIG" --config-sha256 "$CONFIG_SHA256" \
  --corpus "$CORPUS" --corpus-sha256 "$CORPUS_SHA256" --image "$GPU_IMAGE_DIGEST" \
  --mount "$DERIVED_MODEL_DIRECTORY" --mount "$ORIGINAL_MODEL_DIRECTORY" --mount "$DFLASH_DIRECTORY" \
  --cache-semantics warm --out "$OUT"
```
