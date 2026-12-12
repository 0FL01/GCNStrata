# R7: fixed two-row HC5 + Q8_1, research only

Base `fb515b60`, actual-frame reader and graph comparator from `0087429e`, first consumer from `2909a6f9`. No runtime dispatch change. The two tokens share weights, **not** accumulators. No new arithmetic, weight layout, pack or persistent storage required. No GPU execution yet.

| arm | down + up CTAs | threads | VGPR / SGPR | compiler waves/SIMD | issued BF16 MiB |
|---|---:|---:|---:|---:|---:|
| selected `gr_one_kernel<2,true,1,true>` | 66 + 256 | 256 | 73 / 30 | 3 | 16.125 |
| pair-up256 | 66 + 256 | 256 | 80 / 28 | 3 | 12.125 |
| pair-both128 | 65 + 512 | 128 | 59 / 26 | 4 | 8.0625 |

All three zero scratch and spills, 48 static + 8192 dynamic LDS bytes/CTA. Q8 consumer 14 VGPR / 13 SGPR, no spills. These are compiler ceilings: 64 KiB LDS allows only seven 128-thread CTAs (14 waves/CU), not eight. More importantly the 65 paired Down CTAs provide only 130 useful wave64s vs selected's 260, before Up can compute. Less latency hiding and twice the Up arrivals could erase the savings. This is not a pure Down ablation: Up width changes too.

- Selected loads two copies each of 4 MiB Down, 64 KiB Inject and 4 MiB Up. Issued bytes are logical matrix reads, **not measured HBM**. Unique footprint stays 8.0625 MiB. Adjacent selected Up CTAs may already hit L2; the larger opportunity is avoiding the second token-major Down pass. Paired Down reads 65 × 64 KiB XN vs 66 × 32 KiB selected, from a 64 KiB working set. Up lo reads 512 KiB (256 KiB selected and pair-up256). Not a 2× HBM prediction.
- Both candidates replace two passes of 32 Up rows/token with a single pass of NT/8 rows for both tokens. Four chunks per lane, `(p0+p2)+(p1+p3)` then XOR 4/2/1, lanes 0 and 1 own residual and gate, channel order unchanged. Same residual recomputation, no norm-once shortcut. Saved assembly shows four vector weight loads before Up wait vs eight selected.
- pair-up256 retains selected norm and Down bodies. pair-both128 uses two virtual halves for norm, same eight partials in order. Each Down wave64 has two independent XOR32 rows, no wave64 reassociation. First two weight vectors precede norm wait in ISA. Each lane unpacks once for two FP32 dot8 chains. Ping-pong LDS holds two 512-float tiles per token, one barrier per tile. Host-enumerated virtual norm indices, tile half addresses and exhaustive unique Up ownership for both widths.
- The first eight Down CTAs publish before waiting on word 0. Every Down CTA publishes both-token completion collectively via word 16 (66 or 65 arrivals including Inject); no Up CTA reads lo/rs or writes aliased residual before this gate. Last Up arrival on word 32 resets via `one_reset`. Same gfx906 prefix scheduling assumption as selected. Only T2 with injection. No partial-token consumer.

## CPU build on amude

`~/strata-rd/hc-exact7` contains base `include`, `src/kernels/cuda`, `third_party/ggml` and both probe files. Built there without executing the ELF:

```bash
/opt/rocm/bin/hipcc --offload-arch=gfx906 -std=c++20 -O3 -DNDEBUG \
  -DSTRATA_GEOMETRY_Q4_LITE=1 -DSTRATA_HIP_GFX906=1 -DSTRATA_Q6K_EXPERTS=1 \
  -Ithird_party/ggml -Iinclude -isystem include/strata/platform/hip_compat \
  -Rpass-analysis=kernel-resource-usage -save-temps bench/qwen4_decode/hc_exact7.cu \
  -o hc_exact7 >build.log 2>&1
grep -EA8 'Function Name:.*(gr_exact7|gr_one_kernelILi2ELb1ELi1ELb1|hc_consume)' build.log
```

ELF SHA256 `596a5da458237208a21094cc057f7b4981564a4e57d2763cbfaa4ddeaf769b2f`; gfx906 `.out` `0a40b17f8c654b4ab822643f79de3f80e6cc7e163ca19dd9592976ac9a0c73f5`.

## Pending authorized GPU window only

With lab lock and GPUs free, from build directory:

```bash
set -eu
out=$(mktemp -d "$PWD/results.XXXXXX")
pack=/mnt/data-hdd/models/qwen4-35b-a3b-derived-20261208/pack-trunk40
dir=../architectural-frontier-20261211/evidence/e12-hc-capture-t2-r0/01-hc-capture/hc-capture
for h in 1 0; do
  p=$dir/hc-p7-d0-v3-l0-h$h
  ./hc_exact7 "$pack" "$p-w5-t2.bin" "$p-w6-t2.bin" 8 0 32 >"$out/h$h.jsonl" 2>"$out/h$h.stderr"
  grep '"kind":"cost"' "$out/h$h.jsonl"
done
```

Host-checked four 198912-byte headers, layer 0, apply masks 3/0, injection enabled. Require byte equality of R_after, lo, rs, inject and mixed against both captures; XN and Q8_1 against selected. Poison producer buffers on bind, check finite values and counter reset, candidate A/B/A, in-place and eager replay. HIP event samples include the consumer every iteration, 32 repeated independent calls on frame A, alternating ABC-CBA and ACB-BCA. Compare within each half only. Repeated weights are not model-cache behavior. Neither bit parity nor latency nor qualification follows from the CPU build.
