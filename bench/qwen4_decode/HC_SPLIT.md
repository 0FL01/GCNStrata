# Tile32 regression isolation (same ELF)

Operator reported R9 → [hcmicro-r0](HC_TILE32.md) → R9: 160.10 → 147.99/149.81 → 159.66 t/s. The faster isolated HC result did not carry over. These switches isolate hypotheses, not a proposed promotion.

## Arms

`~/strata-rd/pp10-hcsplit/build/strata` SHA256 `8b22edec11cb293957af1ec07dd1fa5b61af2566dde4e35c51b19e368564e67d`. Built with `sh build.sh` from pp6, copied pp10-hcmicro source with only `src/core/verify.cpp` changed. `strata-poly` SHA256 `7bcac751dccbc26ff68dff24781782b49be35c03d761db1a04891fb9a93c63e9`. HC object identical to hcmicro-r0. Neither executable run here.

Use the same pinned R9 inputs and settings, including GDN front, MICRO2 and LFUSE policies, with `STRATA_GFX906_QSA_ROW=1 STRATA_Q4_MICROPIPE=4 STRATA_SH_STREAM=1 STRATA_QFUSE=0 STRATA_QFUSE_HC=0 STRATA_HC_ONE_UPT=1 STRATA_HC5_Q8=1` in each lab config. Keep `STRATA_HC_ONE_UCOL`, `STRATA_HC_SPLIT`, verifier profiling, node listings, timing, capture observers and tracing unset for throughput. Use separate processes. `STRATA_HC5_HALF=none` runs the same startup parity as all candidates but records ordinary HC5 + quantizers. Original switch `STRATA_HC5_Q8=0` ignores both new selectors. With `=1` and no other selectors the default remains `both/reuse`.

Per n=2 layer, expected node counts for the three **input** quantizers only (attention, shared, routed). The HC read count stays two. Shared mode matters only with FFN Tile32.

| STRATA_HC5_HALF | STRATA_HC5_SHARED | attn / shared / routed | shared gate/up input | graph nodes removed |
|---|---|---|---|---:|
| none | own | 1 / 1 / 1 | sh_xq | 0 |
| attn | own | 0 / 1 / 1 | sh_xq | 1 |
| ffn | own | 1 / 1 / 0 | sh_xq | 1 |
| ffn | pad | 1 / 1 / 0 | nat_xq | 1 |
| ffn | reuse | 1 / 0 / 0 | nat_xq | 2 |
| both | own | 0 / 1 / 0 | sh_xq | 2 |
| both | pad | 0 / 1 / 0 | nat_xq | 2 |
| both | reuse | 0 / 0 / 0 | nat_xq | 3 |

Bracket `none/own → attn/own → ffn/own → ffn/reuse → both/reuse → none/own` and reverse. If FFN reuse loses, add `ffn/pad` (and the corresponding both controls). `own` versus `pad` holds the shared quantizer and its stream position fixed while changing the reader pointer. `pad` versus `reuse` holds the reader pointer fixed while removing that actual kernel. This latter contrast includes scratch traffic and cache effects as well as scheduling, not just launch overhead. Use unmetered clean processes, fixed prompts, caps and cache state. Check IDs, width distribution and committed results; adaptive changes can move aggregate t/s.

## What the code does and what to verify

- HIP `q8_attn` only skips `quant_in(xm,N)` before GDN or QSA. `il_ready` starts false, interleaved MMVQ is unsupported on gfx906 and HIP's `launch_pdl` is a normal launch. GDN paired projection still reads the same `xq_`; the pair predicate, recurrence `m2` test, QSA projections and *output* quantizers do not depend on `q8_attn`. `native_gdn_front` may itself decline for shape, packed weights or wave policy. Compare `n2_gdn_pairs` and `n2_m2` per owner and width; a difference across arms is unexpected.
- FFN HC precedes either existing fork. `own` leaves the shared input launch on the shared stream while removing the main-stream routed quantizer. `pad` runs that shared launch into private `sh_xq_` but reads `group_xq` just like `reuse`. Shared SwiGLU later replaces private scratch on its own stream. `nat_xq_ + tb*2304` stays read-only through the join. HIP ordering here comes from stream and event edges, not pointer aliasing. No new event, barrier or graph replay branch. The n3 path is unchanged.
- Shared pairing requires LFUSE admission, pair enabled, matching Q8_0 types, exact policy and unpacked weights. `native_mmvq_pair` checks a non-null input, not its provenance. `n2_shared_pair_requests` counts requests **not** successes. Check actual paired kernels separately. `sh_fork` now counts all two-row forks including `own`, not just reuse. `n2_quant_attn`, `n2_quant_shared`, `n2_quant_routed`, `attn`, `ffn`, `shared_reuse`, `sh_fork` scale by `n2_groups * layers`. T4 on a ten-layer owner has factor 20. Require parity PASS on every device. `n3_unfused` remains 20 on T3/T5/T7 there.
- `record_window` runs at capture; flags, selection, counters and the Tile32 device check do not execute at each `cudaGraphLaunch`. Logging is CPU only. Only `pad` deliberately adds work versus reuse. No graph timings are inferred from the static checks.

For **separate diagnostic captures only**, set `STRATA_VERIFY_NODES=3` on each arm. The existing observer now prints full kernel names with counts and a direct edge census using `hipGraphGetEdges` around HC5 T2 and the quantizers. Compare matching device/T, not enumeration order. Look for `gr_one_kernelILi2ELb1ELi1ELb1ELb1` (Tile32), `gdn_front_waveILi2` and `native_mmvq_multi_kernel` with `Q80Block` and `Li2ELi4ELi1ELb0ELb1E` or `Li2ELi4ELi1ELb1ELb1E` (two-column pair, TSUM off/on). The raw kernel census includes other quantizers and widths too. A missing edge listing or unknown HIP kernel names are not evidence of no dependency. Actual edge counts, hardware parity and the cause of the slowdown remain pending.
