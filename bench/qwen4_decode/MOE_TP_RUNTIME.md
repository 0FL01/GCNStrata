# Qwen4 output-row MoE tensor parallel candidate

Status: CPU layout/planner oracle passed. Exact gfx906 compiler accepted the
kernel and verifier translation units. Full coherent runtime build and hardware
qualification are separate gates; no speedup or token parity is claimed here.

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
174,580,992 checks passed. This is a metadata/layout proof, not a floating-point
GPU oracle.

For hardware, use one coherent full engine linked from a single source snapshot
and the exact amude compiler/runtime ABI. Run the existing full-engine campaign
driver twice with identical fixed T4 controls and token inputs, first without
the variable and then with `STRATA_Q4_MOE_TP=1`; retain the same binary hash.
The campaign is exclusive on all four cards. Verify token IDs, accepted/offered
draft counts, recurrent/KV state, STOP recovery, and absolute noninitial-window
latency. Only a passing screen justifies fixed T8, adaptive AgentOps and 350K
capacity gates. Keep source, binary and model hashes in the private packet and
publish a sanitized measurement receipt after the gates.
