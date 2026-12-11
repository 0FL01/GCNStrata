# Cooperative Q4_K unpack into A128 LDS

This additive control follows the global-staging checkpoint
`0fb9d4462c6fd95f85a7b99e96363bc4249d705a`. The first worktree/commit remains
unchanged and buildable. Both candidates now live in the same standalone
`qwen4_mmq_expanded_probe` target; runtime integration remains absent.

## One mechanism to distinguish

The new loader reads each native packed word once per live CTA/K block and
writes its low/high byte codes cooperatively into the same A128 LDS half.
Sixteen threads cover one row: each thread loads one packed word and writes
two four-code words. Two phases cover the original K256 block. There is no
global staging read or expansion kernel in this arm.

The integer-dot/FP32 consumer is exactly the same `dot_half` as the global
candidate. Original metadata, original 256-thread I/J selection, Y loads,
barriers and writeback are shared. The Q5_K down path is unchanged. This
separates the cost of global materialization from the direct-code consumer.
It does not introduce a new GEMM arithmetic or a tile sweep.

At the actual full-order layer-8 capture, the native packed-code load source
extent remains 475 MiB, versus 950 MiB for the global-code consumer. The
230-MiB expansion read and 460-MiB expansion write disappear from the timed
chain. LDS code writes still double relative to stock; register pressure,
LDS read/issue cost and compiler unpack hoisting remain empirical questions.
These are source extents, not measured HBM transactions or a speed prediction.
J64 shared memory remains 28992 bytes in both direct-code candidates.

## Controls and acceptance

All experimental flags default to zero. Set exactly one candidate flag;
setting multiple I64/wave8/global/LDS flags is rejected.

- Stock: `STRATA_MMQ_PROBE_Q4K_EXPAND=0` and
  `STRATA_MMQ_PROBE_Q4K_LDS_UNPACK=0`.
- Global staging: `STRATA_MMQ_PROBE_Q4K_EXPAND=1` and
  `STRATA_MMQ_PROBE_Q4K_LDS_UNPACK=0`.
- LDS-only: `STRATA_MMQ_PROBE_Q4K_EXPAND=0` and
  `STRATA_MMQ_PROBE_Q4K_LDS_UNPACK=1`.

The other environment values, actual manifest/capture, native-weight ranges,
full-chain invocation and clean identity/lease contract are described in
[the first prototype](Q4K_EPHEMERAL.md). Root owns build and hardware work.
Use the same actual ELF across stock/global/LDS comparisons, retain raw event
samples and alternate process order. Prefix oracle/guard admission precedes
the complete 2560-token capture. No standalone GU-only result qualifies either
candidate; global expansion is included in its full event chain.

For the full fixture, LDS-only must report `q4k_lds_requested=1`, all fifteen
actual GU groups applied, original J/CTA counters, zero global applied groups,
zero expansion launches and `expansion_timed=false`. The global arm instead
requires one expansion launch, fifteen global applied groups and zero LDS
applied groups. Stock reports zero for both. Requested flags alone are not
dispatch evidence.

The target deliberately keeps its 512-MiB scratch allocation in all arms to
hold allocation conditions constant. LDS-only never accesses that payload
inside the timed kernel chain. The untimed staging integrity check expects
all scratch words to retain poison and nested `active_experts=0` in stock and
LDS-only; global staging expects 230 active expert regions. All arms retain
fourteen guarded allocations, 1792 outer guard words, the original 36864 Q8
read-guard bytes and full original-input readback. The complete final timed
down and fresh poisoned GU/down word comparisons remain required.

The equal scratch reservation is a benchmark control, not a proposed runtime
cost for LDS-only. A later standalone runtime admission could remove that
unused allocation, but that is not implemented or qualified here. Likewise,
untimed validation readback/poison traffic is not part of the clean GPU event
metric. This distinction must remain explicit in the hardware receipt.

## CPU proof and limits

Eight CPU proof/contract tests and sixteen host regression tests pass. The
harness executes the actual new loader body and the pinned original helpers.
It checks both the first and last row tiles for every original Q4 I/J shape
and all eight K blocks. Global and LDS-only code regions each compare 786432
LDS words, with equal metadata/guard regions. Each candidate matches 884736
intermediate ordered-fold output words against the original packed Q4 path.

The complete synthetic expert staging proof remains 524288 words, plus 32768
exhaustive packed-byte cases. Three negative witnesses cover a changed code,
a dropped min fold and a native packed-byte mutation reaching the actual
LDS loader. Source pin drift remains a hard failure. Host syntax and default-
off/wrong-target controls pass; these tests do not execute HIP or a 512-MiB
GPU chain. Temporary generated files and binaries are removed.

The [CPU control receipt](receipts/q4k-lds-control-cpu.json) records current
source/test hashes. The first global-only receipt remains historical and is
bound to its own unchanged checkpoint. Actual HIP compilation, compiled ISA
and resource inspection, actual-weight word parity, full-chain performance,
peak full-model VRAM, native state and E2E gates remain open. No gain is claimed.
