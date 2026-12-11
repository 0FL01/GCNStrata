# Next architecture-agent handover

**Next objective:** a substantially more efficient multi-GPU inference architecture capable of ≥200 generated tokens/s, single stream, on correctly completed real AgentOps tasks. Improve TTCR and prefill; retain actual 350K continuation, deterministic own state and working warm prefix reuse.

**PP4 is the production baseline, not an architectural requirement.** Execution architecture, ownership, scheduling, memory layout, speculative verification and arithmetic may be replaced. Architectural R&D is active; use the goal for the latest measured decisions.

## Access and source

- Canonical checkout: `/home/opencode/ai/strata-mi50-lain/GCNStrata`, branch `main`, origin `https://github.com/0FL01/GCNStrata.git`.
- Private SSH/Git instructions: `/home/opencode/.config/gcnstrata/access.private.md`. Credentials and keys remain in their private stores.
- nc-lab account `opencode`; amude account `radneon`; installed production `/home/radneon/strata`.
- Read [AGENTS](../AGENTS.md), [the architecture goal](goals/2026-12-09-qwen4-decode-frontier-gfx906.md), and affected source. [EVIDENCE](EVIDENCE.md) indexes exact historical code/results; do not reread the entire campaign.

## Working production

e12 source `e12e899feb9d40353267c149f2876946aa184e56`, ELF SHA `ae46a9d6372bee221386f938dc46f307a98de05d9615572ee2b55b408291d0b2`.

Config: `~/strata/configs/qwen4-35b-a3b-q4km-pp4-dflash-micro-min2-e12e899-cache6-20261211-v1.json`. Keep its existing image, frontend and release mounts paired. Cache policy **6 / 16384 / conversation parking 0**. Current PP4 has all 10,240 experts resident, 350000 context and INT8 KV.

Direct warm AgentOps baseline: **8/8 PASS, 115.587 t/s, TTCR 275.712 s** across two rounds. Historical relay TTCR 420.781 s includes different transport overhead. Historical own replay and actual long OpenCode continuation remain valid for unchanged e12.

Cleanup verification at **20:21 UTC+3, 2026-12-11** confirmed healthy/loaded e12, actual ELF/cache arguments and successful two-turn prefix smoke: **1573/1596 prompt tokens reused (98.56%)**, 23 fresh. This is a recovery check, not a speed baseline. At 20:25, three old `gcn-r17-p0-cache6-20261211` maintenance rules were removed; unrelated firewall rules stayed unchanged. Authenticated host access returned 200, unauthenticated access 401.

All owned GPU/build jobs ended. No candidate was promoted. Nine noncanonical worktrees were removed after exact published-tip verification.

## Critical path and architectural freedom

Warm e12 averaged **3.100 generated tokens/window**, **22.523 ms verifier**, **3.112 ms draft**, **0.881 ms commit/emit**, **0.088 ms staging**. Actual warm T2/T3 phase traces on original-expert source 7a8 measured mixer **6.984/8.043 ms**, routed experts **4.595/6.381 ms**, HC **3.487/4.052 ms**. Narrow windows run serial PP4; balancing stage lengths alone cannot remove their total critical path.

Four Radeon Pro VII / Vega20 gfx906 cards provide **16 GiB HBM each**, wave64 and 60 CU/card. Host usable RAM is about 121 GiB; up to 80 GiB is available when useful. The [goal](goals/2026-12-09-qwen4-decode-frontier-gfx906.md) retains measured arithmetic roofs, observed PCIe links, transport timings and their limits.

Previous helper EP/TP and 352-phase permanent TP variants lost to their comparator. That does not ban EP or TP. Preserve **full40 head-sharded EP4 source 6499676c**, its 80-exchange ownership/state protocol and QSA successor 9469558c. They are useful unfinished architecture, not qualified production.

## Preserved useful work

Exact refs are indexed in [EVIDENCE](EVIDENCE.md) under `archive/architecture-reset-20261211/`:

- Live-only DFlash carry + QSA V6 + commit error drain: runtime **0efd89bc**, handoff **8a5d017c**. Compile/link and host checks passed; final ELF **8f4ca04d…** has **no hardware/live/state/350K qualification**. Earlier snapshot caching passed tasks but worsened TTCR.
- G16 bulk: probe source **c4c6a142**, evidence **fa1ce13f**. Actual T512/layer10 component **4.686→3.515 ms (−25.0%)**, strict checks PASS; limited layouts and synthetic routing weights are recorded. Runtime dispatch unchanged; full-model qualification pending.
- HC **7a8eb55b**, unbuilt Rows4 **b80933bf**, independent GDN **9363fedb**, QSA observer **27a8706e**. HC/GDN each failed 2/4 warm tasks; useful source is archived.
- Arithmetic-preserving router: 4/4 at **117.507 t/s /135.395 s** versus original 7a8 **115.307 /136.933**. Parallel commit: matched native **118.714 t/s** versus **115.658/114.968** controls. These are scoped observations, not a qualified combined release; drain-fix proof is **8b078533**.

Phase, Coeff16, Front32+Coeff16, separate Front32 and HC/GDN are closed unchanged for release. See [reviewed evidence](goals/2026-12-11-native-frontier-evidence.json), not old candidate launch instructions.

## Cleanup boundary and tools

Temporary source/build directories, candidate configs/launch profiles and the rejected Phase release selection were removed from the active environment. Essential raw results, exact configs, ready ELFs and manifests are in the verified private packet indexed by [EVIDENCE](EVIDENCE.md). Source remains in published Git refs. Production weights, drafter files, active frontend mounts and architectural input fixtures were preserved.

Keep `bench/qwen4_decode/profile_native.py`, permanent `tools/agentops/harness.py`, `tools/qualification/prefix_cache.py`, and installed `~/strata/stratactl`. Adapt the existing profiler for new ownership; do not create another framework.

Compatible GLIBC 2.43 image `sha256:4506bd552794158aa2f5fc161f2250b700b5a79be66b17a1e18c77a2a2c47398` remains available for host-built ELFs. e12 retains its original image. Do not silently substitute experimental source into production.

The architectural task is active. The goal and ledger supersede the cleanup snapshot above.
