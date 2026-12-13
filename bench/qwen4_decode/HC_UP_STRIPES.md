# R20 BF16 HC5 Up discriminator

Research target `hc_up_stripes` only. Control is the selected R19 T2
forward/direct Tile32 (FLOW3) on `970a568b`. No serving selector. Same
66 producer and 128 consumer CTAs, same token-local Down acquire, same
residual, norm, Down/Inject, gate layout, HC sum and Q8 writer. The exact
8-FMA chunks, `(0+2)+(1+3)` and XOR 4/2/1 reduction are unchanged.

FLOW3 reads only the first 64 rows before waiting. Instead of the R16
one-octet-per-column remap, keep both original sets of 16 columns. Hold
96 rows in registers. Reuse an 8-float lo fragment across three stripes
in reduction order before fetching the next fragment. `rolling96` recycles
those registers for the final 32 rows, overlapping that fetch with the
first three reductions and gates. `lds128` preloads those last rows into
16 KiB of per-CTA LDS above lo and gates (17,920 dynamic bytes total).
Only immutable weights move before the acquire. Budget includes 48 bytes
static LDS. The alternative unstriped lo schedule spilled in both arms.

## Build and CPU check on amude

`~/strata-rd/swift20-hcup` uses `../swift19-final/source` plus the three
code/build files in this commit and the same llama dependency and build.sh
options. Change the Ninja target to `hc_up_stripes`, jobs to 3, omit the
server hashes. No CPU-only timing claim.

```bash
cd ~/strata-rd/swift20-hcup
nice -n 10 bash build.sh
nice -n 10 bash inspect.sh  # local convenience: gfx906 disassembly and compiler remarks
bash cpu.sh                # HIP_VISIBLE_DEVICES=-1, HC_CPU_ONLY=1
```

CPU markers: `cpu_up_exact` twice per pair (captured lo × Swift pack BF16
Up, canonical 32-lane vs striped octet tree, 16,384 rows each), then
`CPU_ONLY`. Actual archived E12 A/B T2 body inputs, **not** fresh R19
trajectories. See `201ba02a:bench/qwen4_decode/HC_NATIVE_PAIR.md` for
weight provenance. No GGUF offsets or native paired arithmetic required.

## Later authorized GPU screen only

In the isolated lab with the GPU lock, Bash, from the same directory:

```bash
set -eu
unset HC_CPU_ONLY STRATA_HC_ONE_UCOL
frames=../architectural-frontier-20261211/evidence/e12-hc-capture-t2-r0/01-hc-capture/hc-capture
pack=~/models-nvme/swift-qwen4-derived-r12-20261212/pack-trunk40
for a in "$frames"/*w5-t2.bin; do
  STRATA_HC5_Q8=1 STRATA_HC_ONE_UPT=1 STRATA_HC_FORWARD_DIRECT=1 HC_UP_GPU=1 \
    build/hc_up_stripes "$pack" "$a" "${a/w5/w6}" 9 0 32
done > timing.jsonl
```

Require all eight `gate` entries (`flow3_exact_AB`, `alias_ABA`,
`xn_and_q8`) and `PASS_OWN_REPLAY`. FLOW3 checks five arrays against each
capture; candidates compare all five plus XN and Q8 bytes against FLOW3;
standalone MoE quantization, in-place, eager and graph checks are untimed.
Compare `cost` p50/p95 by fixture and half, rotating forward/reverse
same-frame graph samples. This is warm component time, not TTCR or a
claim about production speed. Reject regressions or mismatched output.
