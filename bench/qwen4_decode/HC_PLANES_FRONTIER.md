# HC arithmetic frontier — 2026-12-11

## Outcome and scope

The complete norm-once F32 and FP16 DOT2 chains did not beat the selected
`fused_gr_check()` baseline on the actual T3 layer0 FFN-half captures. They are
retained as negative component evidence, not serving dispatches or AgentOps
qualification. In particular, the earlier Full40 runtime's unchecked/plain HC
dispatch is a different baseline; its initialization ablation is separate.

Geometry is N=2048, four HC channels, D=8192, rank256 and four injection rows.
The tested actual T3 fixtures are `hc-p7-d0-v3-l0-h1-w{5,6}-t3.bin`, with pending
injection on all three rows. Timed graphs repeat one fixed-input HC operator32
times; they are not an evolving layer chain or a full speculative window.

## Measured costs

Clean complete-HC medians, sixteen samples per arm:

- F32 norm-once v5: selected47.229968us, candidate60.119968us (+27.29%).
- DOT2 R1 matched three-arm run: selected47.109969us;
  single-plane61.194967us (+29.90%); dual-plane73.839940us (+56.74%).

Every active captured row passed an independent T1 HC invocation against its
batched result, all five public arrays passed same-graph A/B/A and eager/graph
identity, and in-place `R_after==R` passed with the real nonzero apply mask.
The selected baseline reproduced the original captured public arrays exactly.

The earlier fused norm/down v2 was also negative: actual layer0 attention-half
T2 selected38.279969us/candidate66.004969us; T3 44.649970/95.224969us;
T8 108.839907/350.814790us. Those are different half/input fixtures from v5 and
R1, so their cost differences are not a matched norm-only ablation. V2 used
separate R input/output buffers and was never eligible for runtime in-place use.

## What the phase evidence establishes

V2 recomputed the channel norm in65 down-row groups. Its T3 PMCs reported zero
LDS bank conflicts, but large repeated VALU/LDS work. The v5 materialization
removed that repeated norm and its large down LDS allocation.

In42 complete actual-T3 triples from the v5 kernel trace, median norm/down/up
durations were7.52/33.4395/19.84us. The median sum and whole triple span were both
60.9595us, with zero median inter-kernel gap. These are instrumented diagnostic
durations; the clean complete cost remains authoritative. The remaining down
projection dominated. Reducing launch count alone is not a measured explanation
for this candidate's deficit.

DOT2 R1 has zero private scratch in all18 candidate kernels and contains FDOT2
in all16 projection instantiations. T3 descriptor VGPR allocations are24/36 for
single/dual down and52/28 for single/dual up. Static metadata is not achieved
utilization. The arithmetic density benefit did not translate to complete HC
speed; a phase trace is needed before assigning its loss to a specific stage.

## Arithmetic and independent checks

`hc_dot2_planes_probe.cu` loads original BF16 matrices and refuses any weight
that does not round-trip bit exactly through FP16. It stores down/injection
rows contiguously and up weights as `[Kpair,D]` packed FP16 pairs. The full
host audit covers240 tensors in40 layers and80 layer HC halves:338,165,760
values, zero changed bits. It does not cover the final output HC tensors.

The single plane is RN16(x). The second plane is RN16(x-F32(RN16(x))). FP32
high/low accumulators combine once per lane before the fixed wave or split
reduction. The norm and gate's XN remain FP32. A single CTA owns each complete
token/channel norm, which makes the residual write safe when R input/output
alias. All projection/materialization launches are inside the timed operator.

The scalar FP64 projection reference reads original row-major BF16 matrices,
not the GPU pair layout. It independently rounds the activation operands and
uses the candidate's canonical FP32 R-after/RMS inputs. It is a projection
reference; norm state has separate own-state and in-place checks.

On the actual T3 FFN half, single-plane mixed-output error versus the selected
BF16 operator was max4.67866659e-4, RMS3.41039355e-5; dual-plane was
max2.98023224e-7, RMS2.57081624e-8. Errors against the independently rounded FP64
projection reference were max2.38418579e-7 and2.98023224e-7 respectively.
Neither component agreement nor these small errors establish model quality.

## Reproduction and pins

The standalone probe links the existing built `fused_gr.cu.o`; it adds no
serving target, lifecycle script or new benchmark framework. Its arguments are:

```text
hc_dot2_planes_probe PACK FRAME_A FRAME_B CYCLES [DEVICE0] [GRAPH_REPEATS32]
python3 hc_fp16_representation_audit.py PACK NEW_OUTPUT_JSON
```

Use the existing owner-queued profiler/stratactl workflow for hardware runs.
The probe emits two `cost` records distinguished by `arm`. Actual T8 inputs
also run T2/T3 prefixes, explicitly labeled as prefixes, not actual-width
trajectories. Kernel-trace regex: `hc_dot2_(norm_once|down|up_mix)`.

R1 source commit is87cc59f4. Source SHA256:
`2d093f7be00c28f71598d5c0c9b90c56f434df7430d55805eb0ab9d2ab75f681`.
R1 ELF SHA256:
`b5d4f00aada91bc749b5c514cd93fe80fdd1563fe804318b2da118ba79ade299`.
The full80-half audit JSON SHA256 is
`b7d4d6254de5f85551ff357e9b15cfa9b1f580ec0f34c36acbc3b3ad8676e46b`.
The linked selected-HC object SHA256 is
`5736f60d92d11b520b2d11363b07048862c5624972d1c0dbcf889194f9f0011f`.

Private hardware evidence labels are `hc-w64-v5-t3-half1`,
`hc-w64-v5-t3-trace`, and `hc-dot2-r1-t3-half1`. R1 source/ELF/audit/ISA snapshots
are immutable under the matching `hc-dot2-planes-frontier-20261211/r1` run root.

Retention limitation: measured v2 ELF SHA256 was
`fc686992cb1433b7c76189dbfc88cc6ebb1d791331919cf30ba1abeadb3317ba`.
An intended read-only `llvm-objcopy --dump-section` invocation without an output
file rewrote that ELF after measurement. No byte-identical original ELF is
retained. Its committed source2b91fe46, source hash, results and an explicitly
separate forensic derivative are retained. The derivative is not the measured
ELF; production and transport ELFs were unaffected.
