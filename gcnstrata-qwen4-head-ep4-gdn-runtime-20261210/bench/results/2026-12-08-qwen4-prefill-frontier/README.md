# Qwen4 gfx906 prefill frontier

This is an active R&D receipt. Component speedups are not accepted E2E gains.
Production remains the original Qwen4 baseline until the lifecycle and workload
gates pass. The full request and mutable plan are in
[the goal journal](../../../docs/goals/2026-12-08-qwen4-prefill-frontier-gfx906.md).

## Identity and reproduction

Published source baseline: `2a8a0972c1e86223309b088d11ec6aef7b48ec1f`.
Actual selected ELF:
`719875aa6cc6cd7362173806a2e0b2b77ad5a83516fb3973fecb23f8b44b7ecd`.
Selected config:
`c4a1815b745ddeab23b749d97bcb72f00a1a4c5cd3b0da38e6e153674cb78d09`.
Container:
`sha256:bccb7ee7e7a78274519db9a43ba63c34ddd2e74bb60f8764a8f50aaee1f2c646`.

Every round binds its actual ELF, scripts, plan, frozen inputs and selected
rollback files in `pins.sha256`. `lease.sh` uses both installed GPU locks and
the installed controller; it removes only its owned candidate, waits for empty
KFD, rechecks identities and recovers the same selection. Each completed round
has exit 0 and healthy restoration evidence. It does not reselect Flash-Next.

Actual device 0 identifies as AMD Radeon Pro VII, gfx906:sramecc+:xnack-, wave64,
60 CUs. Historical MI50 directory names are not a silicon identification.
No clocks or power limits were changed.

Raw logs/captures remain on amude below
`/home/radneon/strata-rd/qwen4-prefill-frontier-20261208/`.
The per-round raw manifests bind their identities. This repository keeps compact
metrics, plans, numerical results, owner summaries and recovery records; private
AgentOps text/token IDs and model tensors are not published. Diagnostic phase
arrays were removed from the compact E2E rows, whose original file hashes remain
in the raw manifests.

## Round 01: clean QSA ABBA baseline

ELF `851e6c071694cee16a885dbb3a605cae927341b0d5a0ceedfb10e68da6d41995`,
the prior main-tree QSA candidate. A1/B1/B2/A2 share the same ELF; only B enables
`STRATA_PATTN_GFX906=1`. No timing/state/profiler variables are present.
Presence-tested `STRATA_PREFILL_TIMING=0` would not have been clean.

All prompts have exactly the same frozen token IDs, ckpt=0, prefix reuse 0,
all 10240 experts resident and capacity 350000. Cap is 32 output tokens.
Median of two observations per arm, not a confidence interval:

- 256: 177.6 -> 175.4 PP, -1.2%.
- 2048: 718.3 -> 707.4 PP, -1.5%, with appreciable warmup/spread.
- 8192: 1134.2 -> 1205.2 PP, +6.3%.
- 16384: 1743.4 -> 1815.6 PP, +4.1%.
- 32768: 1952.1 -> 2037.7 PP, +4.4%.
- 65536: 2211.7 -> 2332.5 PP, +5.5%.

All four output-ID sequences and MTP accepted/offered counters match at each
length. This short decode screen is not sustained decode qualification.
A1 initial startup overlapped a brief CPU-only HC compilation; final acceptance
requires a later repeated screen without compilation. The operating profile uses
pipe0 below 16K, pipe1024 at 16K and pipe512 at 32/64K.

## Rounds 02–03: HC and actual routed MMQ

Round 02 uses actual HC weights and deterministic synthetic BF16 activation.
Round 03 captures real layer-0 attn/ffn inputs at T4096/2560, and actual MoE
activation/routing at layers 0, 8 and 32. The instrumented/capture runs are
diagnostics, not speed evidence.

HC uses original BF16 weight bits and FP32 accumulation with explicit instruction
ordering. On real attn input:

- T4096 down: hipBLAS 6.9335 ms -> BF16 LDS K16 5.0921 ms.
- T2560 down: hipBLAS 4.9115 ms -> BF16 K16 3.4473 ms; F32 K16 3.4203 ms.
- T4096 injection: hipBLAS 3.0212 ms -> exact split-three LDS K16 1.0907 ms.
- T2560 injection: hipBLAS 1.8282 ms -> 0.9150 ms.
- Up improves only about 1.6–1.7%; keep the existing up GEMM.

Output words match exactly for the selected variants. Different injection split
counts change reduction order and fail. Direct split-three without LDS was exact
but slower. Deeper naive K tiles and the tested XOR staging did not improve the
selected down path. The scope is these shapes/captures; the runtime gate initially
admits only T2560/4096. All other paths retain their existing implementation.

The real-weight MMQ probe preserves activation Q8_1 formats, native quant types,
the original per-output K reduction and existing default J selection. It measures
activation scatter/quantization, reference weight gather, gate/up, SwiGLU, hidden
quantization and down; host grouping is outside its event interval.

All 96 round-03 arms have zero changed output words and zero nonfinite values.
Resident pointers alone, in expert-ID order:

- IQ4_XS/Q5_K, T4096: 25.7403 -> 24.258 ms, 5.8% less time.
- Q4_K/Q5_K, T2560: 20.0024 -> 18.6912 ms, 6.6% less time.
- Q5_K/Q6_K, T4096: 29.257 -> 27.825 ms, 4.9% less time.

Descending sorted/default-J resident chains reach 23.768 / 15.367 / 25.748 ms.
These initial sorted probes used descending counts; the runtime helper sorts
ascending and preserves partial groups. Round 04 explicitly replays the runtime
helper and short prefixes before interpreting a runtime policy gain.

No global fixed-J choice won. More precisely, unsorted Q4_K/Q5_K benefits from J16
(18.6912 -> 15.7649 ms resident), but sorted/default J remains faster. This rejects
a blanket fixed-J policy, not all routing-dependent tile choices. ISA/resource
details and donor constraints are in [native GEMM recon](../../qwen4_frontier/NATIVE_GEMM_RECON.md).

## Round 03: GDN and critical path

The actual Qwen4 GDN geometry is S128/HK16/HV32/C8192. Recurrence probes compare
FP16 y and complete FP32 recurrent state at T1,7,8,9,17,63,64,65,164,165,166,
2048,2051,2560,4096. All selected head variants match exactly.

- T4096 default recurrence 15.345 ms -> head 256x16 7.222 ms.
- T2560 9.607 -> 4.523 ms.
- T2048 7.627 -> 3.621 ms.

Runtime admission needs `STRATA_GDN_HEAD=1`; PP/NOY switches alone do not prove
dispatch. The 256x16 version is 5–6% faster than the 128-thread head variant despite
only 32 CTAs on 60 CUs. Occupancy counts alone are insufficient to predict time.
The tested convolution alternatives did not beat the existing tiled convolution
(T4096 0.778 ms versus 0.795 and 2.527); leave convolution unchanged.

Owner timestamps measure the existing host wait/service topology without adding
HIP synchronization. They are not GPU utilization, and overlapping owner times
must not be summed as request wall time.

At 32K: wall 16.496 s, 13 chunks; owner service totals 11.06–11.61 s, last-owner
fill 2.446 s, last-owner callback 2.418 s. At 64K: wall 29.666 s, 16 chunks;
owner service 21.20–22.49 s, last-owner fill 4.581 s, callback 2.566 s.
Owner imbalance is about 5–6%, not an explanation for a twofold gap.

Estimated group-maximum grid inflation at J32 is 4.3–4.8; sorted estimates are
1.41–1.55. This is a geometric diagnostic, not measured speedup.
The phase named gather is activation preparation; resident weight copies are
inside the dequant-labeled region. The old gather percentage is not a bound on
resident-read opportunity.

The last callback includes MTP KV preparation. In this PW0 profile,
`STRATA_MTP_STAGE0=1` is a no-op: the drafter stays on GPU3 because first-owner
placement requires PW>=2. The current E4 path already uploads records in bulk
and synchronizes once, despite a stale source comment describing the older HIP
per-group behavior. A prefill-only batching hypothesis is open; decode policy and
draft arithmetic remain fixed.

## Next gates

Round 04 is a clean same-ELF runtime screen with control at both ends, isolated
GDN/resident/sort/compact/HC modes and combinations. It also checks fused HC and
69 actual-routing MMQ configurations, including prefix tails.
Engine source `a08c9ba455e12f9bd89d7bc3e32def4f8f5f7609`;
ELF `8629d4bffac920eccb95204b1f09a7b317e1444a98d99a2abb264675a4b02e62`.
HC is compiled in but runtime default-off. This paragraph records the planned
screen, not its result.

[Qualification](QUALIFICATION.md) uses the actual 19-request AgentOps packet,
cold/append/parking, four-owner committed state, PP4 disk-session refusals,
both STOP branches and exact reset continuations. Instrumented state timings
are kept separate from clean performance. Full long-context and sustained decode
checks remain gates before any promotion.

## Round 04 result: isolated changes and combinations

The screen completed all 40 clean requests and recovered production (lease exit0).
Every generated ID, accepted/offered count and input hash matched. All 207 MMQ
micro arms (69 processes, three order policies each) had zero changed output
words and zero nonfinite values, including T1/31/32/33/127/128/255/256/512/1024
prefixes of real captures.

Control Q0/Q1 medians are 2038.7 PP at 32K and 2325.9 PP at 64K.
One observation per candidate gives the following 32K/64K PP values:

- GDN head recurrence: 2066.0 / 2405.6.
- Resident MMQ: 2063.3 / 2359.9.
- Resident plus exact full-group sorting: 2094.9 / 2382.5.
- Resident plus compact CTA grid: 2061.1 / 2357.8.
- Separate optimized HC down/injection: 2089.6 / 2436.4.
- First fused HC down/injection: 2073.9 / 2400.6.
- GDN + resident/sorted MMQ + separate HC: **2236.9 / 2568.9**.
- The same combination with first fused HC: 2194.5 / 2522.4.

The chosen combination is approximately +9.7%/+10.4% over the bracketed
QSA-enabled controls. These are exploratory clean E2E results, pending the
state/lifecycle/AgentOps and longer-context gates. First-request 256 PP is not
a stable comparison: Q0 was 135.6 and Q1 178.7; 8K controls were 1206.5/1205.9.
Do not promote the first-request warmup difference as a short-context speedup.

Decisions:

- Keep resident + full-group sorting. The exact runtime helper retains the
  initial ordering for the non-full tail; its real-weight parity is established.
- Reject compact grid as a standalone optimization: the hot component is about
  0.4–0.6% slower and clean E2E does not beat resident alone. Empty-CTA removal
  alone does not compensate its active-CTA mapping cost.
- Select HC separate mode1 over first fused mode2. The old fused kernel has
  38 VGPR versus 30 for down alone and much more duplicated control flow.
  No spills were observed; spills were not the limiting mechanism.
- Keep existing convolution and HC up; neither measured a useful gain.
- Continue into the nearly fixed MTP prefill callback. The first proposed change
  uses independent eight-row prompt capacity while keeping spec4/max_t4 and
  identical written KV cells. It remains default-off until its own exact gate.

The complete [round04 summary](round04/summary.json), component JSONL, plans and
raw-log identities preserve the measurements. Runtime source/ELF identities are
unchanged from the planned screen above.
