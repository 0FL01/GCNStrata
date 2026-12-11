# Qwen4 output-row MoE tensor parallel candidate

The full runtime prototypes are retained on the public research branches
`rd/qwen4-moe-tp-world-20261210` and `rd/qwen4-moe-worldgraph-20261210`.
Their negative performance screens below do not qualify a production change.

Status: complete coherent runtimes and same-ELF full-target T4/T8 screens passed
exact token/work/acceptance comparisons, but the original uncached-input path
and the ordered worldgraph variant are slower. They remain default-off and
are parked without state/STOP/350K/live promotion gates. The separate cached
input/HQ follow-up also passes exact T4 target/work/acceptance but remains
slower; it is parked after the bounded full-runtime screen.

The [actual runtime screen receipt](receipts/20261210-moe-tp-worldgraph-screen.json)
records both pairs, their distinct baselines, absolute noninitial-window costs
and the retained initial format refusal.

## Mechanism and budget

`STRATA_Q4_MOE_TP=1` distributes the routed MoE of all 40 verifier layers over
four gfx906 cards while preserving the original PP4 attention/state owners.
It is mutually exclusive with the EP controls and selective dense TP. Windows
T2 through the configured maximum (at most eight) use the candidate; T1 and
prefill keep the existing local path.

Each rank owns complete output rows, so there is no split-K reduction:

* GU computes 128 of the 512 intermediate channels with the original full
  K=2048 dot and the retained grouped native kernel arithmetic.
* The retained SwiGLU and Q8_1 kernels generate complete 32-channel blocks.
  Each rank publishes its blocks into all four persistent HQ buffers.
* Down computes 512 of the 2048 output channels with the original full
  K=512 dot. Every rank sees the same first-seen expert groups and preserves
  the original top-eight destination slots.
* Each rank calls the original scalar combine on its output columns in the
  original expert order. Only T×512 FP32 sums return to the owner. The owner
  adds its completed shared expert into its original cached `bo_` allocation.

Unlike expert striping, all ranks execute every routed expert group, reducing
the small-group occupancy penalty. The final routed return is T×N, eight times
smaller than returning every T×K×N expert output. At T4 the Q8 intermediate is
18,432 bytes per rank, with 4,608 bytes supplied by each rank.

The [recorded warm kernel trace](receipts/20261210-q8-warm-rounds.json) attributes
7.514744 ms/window to routed GU/down.
An ideal four-way split can therefore save at most 5.636058 ms/window before
communication, planning and launch costs. This is an upper bound from a
diagnostic trace, not an E2E prediction. It cannot alone reach 200 t/s from the
current production baseline. The first falsifier is a same-ELF off/on full
window comparison: require an absolute multi-millisecond gain before spending
time on adaptive live qualification. A component-only improvement is insufficient.

## Lifetime and memory

The existing bounded EP-window epoch, cancellation, stage lifetime and reserve
checks are reused. One peer graph runs on each foreign card for the current
ten-layer owner stage. Owner publication starts before the shared expert, so
remote GU/down can overlap shared computation. All four GU publications finish
before any down kernel reads gathered HQ. The owner joins every completed down
and compact return before publishing the next layer into reused buffers.

There is no independent selective-TP graph waiting on the same queue. Captured
input copies are inspected for the exact expected payload and count. Waits are
bounded and errors remain sticky; hardware STOP/cancel qualification is required.

Local original expert banks are borrowed at output-row offsets. Foreign banks
contain each expert's gate quarter, up quarter and down quarter. Every copied
byte is compared against the immutable original bank at startup. This duplicates
the same weight-byte budget as EP4 while retaining the complete prefill banks.
The existing 768 MiB reserve policy remains required after graph capture. The
350K context capacity gate must be measured on the resulting full runtime.

Unsupported explicit expert dispatch controls are rejected. The normal Qwen4
shared gate must be applied before the combine; deferred shared-gate mode is
rejected rather than silently changing the arithmetic contract.

## Evidence and invocation

Run the host oracle with a C++20 compiler:

```sh
c++ -O2 -std=c++20 -Iinclude bench/qwen4_decode/test_moe_tp.cpp -o /tmp/test_moe_tp
/tmp/test_moe_tp
```

The test exhaustively checks quarter-row byte coverage and original/packed
addresses for supported GU/down format pairs, the unchanged reduction
dimensions, first-seen grouping and original slots for T1..8 with repeated
expert IDs, and disjoint complete Q8 block ownership. The initial result was
174,580,992 checks passed. After adding the actual front-eight-layer IQ4_XS GU
format, 178,390,272 checks pass. The immutable pack uses IQ4_XS/Q5_K in layers
0-7, Q4_K/Q5_K in layers 8-31 and Q5_K/Q6_K in layers 32-39. This is a
metadata/layout proof, not a floating-point GPU state oracle.

For hardware, use one coherent full engine linked from a single source snapshot
and the exact amude compiler/runtime ABI. Run the existing full-engine campaign
driver twice with identical fixed T4 controls and token inputs, first without
the variable and then with `STRATA_Q4_MOE_TP=1`; retain the same binary hash.
The campaign is exclusive on all four cards. Verify token IDs, accepted/offered
draft counts, recurrent/KV state, STOP recovery, and absolute noninitial-window
latency. Only a passing screen justifies fixed T8, adaptive AgentOps and 350K
capacity gates. Keep source, binary and model hashes in the private packet and
publish a sanitized measurement receipt after the gates.

## Measured result and next falsifier

Corrected source `cf475669` preserves all 256 historical output IDs and the
same input work on both fixed-width pairs. T4 keeps A159/O288, T8 A177/O574.
The warm second request grows from 1566.6 to 1778.3 ms at T4, with mean
noninitial windows 26.989 to 31.137 ms (+4.148 ms). At T8 it grows from 2412.7
to 3091.4 ms, with windows 47.076 to 61.516 ms (+14.440 ms).

The full four-stage ordered composite graph (`da7d46e7`) uses MoE TP in both
arms and changes only `STRATA_Q4_MOE_WORLDGRAPH`. It also preserves outputs
and acceptance, but adds 1.602 ms/window at T4 and 2.815 ms/window at T8.
All four copied-weight proofs and post-process empty-KFD checks pass. These
two-request screens establish neither full AgentOps throughput nor state,
STOP or context-capacity qualification. No production change follows.

Source `20687a96` tests a different consumer dataflow. It copies each rank's
published input into cached local scratch before GU, and copies completed
gathered HQ into cached scratch before down. The existing uncached producer
buffers, output-row arithmetic and cached owner destination stay intact; the
change adds no allocation or ABI field. A coherent dependency rebuild verifies
the previous source closure, rebuilds the one changed implementation object,
and retains 142 hash-identical objects. The hypothesis is repeated uncached
consumer cost; its contribution is not established by the negative screens.

That cached follow-up completes job090 in 68.4 seconds after the tree gates,
within the unchanged R5 deadline. All 256 canonical IDs and A159/O288 remain
exact, with empty KFD afterward. The warm second T4 request grows 1566.2 to
1785.6 ms and its noninitial windows 26.981 to 31.286 ms (+4.305 ms). Pooled
two-request TG is 73.628807 to 65.553621 t/s. Thus this consumer-cache change
does not yield a winning runtime; T8 and promotion gates are not pursued.
Cross-run differences against the previous ELF are not an isolated cache
effect measurement. Another attempt requires a materially different dataflow.
