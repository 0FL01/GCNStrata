# Next performance-agent handover

**Objective:** ≥200 generated tokens/s single-stream on correctly completed real AgentOps tasks. Hardware is four Vega20 gfx906 GPUs with 16 GiB each and 121 GiB usable host RAM; PP4, all 10,240 experts resident, 350K context. The cleanup performed no performance R&D or Phase deployment.

## Access and source

- nc-lab account: `opencode`.
- Canonical checkout after cleanup: `/home/opencode/ai/strata-mi50-lain/GCNStrata`, branch `main`, origin `https://github.com/0FL01/GCNStrata.git`.
- Private SSH/Git access note: **`/home/opencode/.config/gcnstrata/access.private.md`** (mode 0600). It replaces the old temporary owner-packet path. Existing SSH keys and Git authentication are unchanged.
- amude account: `radneon`; R&D root: `/home/radneon/strata-rd/qwen4-decode-frontier-20261209`.
- Deployment directory: `/home/radneon/strata`; existing credentials remain in their private installed locations. Do not copy secret values into Git.

Start from current `main` and read [AGENTS](../AGENTS.md) plus [the 68-line execution context](goals/2026-12-09-qwen4-decode-frontier-gfx906.md). Historical journals are available on demand, not required reading.

## Live baseline and first task

e12 source `e12e899feb9d40353267c149f2876946aa184e56`, ELF `ae46a9d6372bee221386f938dc46f307a98de05d9615572ee2b55b408291d0b2`, is restored with config `~/strata/configs/qwen4-35b-a3b-q4km-pp4-dflash-micro-min2-e12e899-cache6-20261211-v1.json`. Cache policy is **6 / 16384 / zero conversation parking**. The old window-02 worker closed with exit zero. Recovery verified healthy/loaded service and 98.81% reuse on an append-only smoke; it is not a new speed measurement. Independent read-only recheck at 17:46:47 UTC+3 confirmed the same running ELF/argv and production as the only KFD holder.

Current matched direct warm reference: **115.587 t/s, 8/8 PASS, TTCR 275.712 s**. The historical relay's 420.781 s TTCR includes different transport overhead; its native speed 115.612 t/s and own replay 28/28 remain separate evidence. Actual OpenCode warm prefix reuse was 98.3%.

**Phase warm screen completed; release rejected:** unchanged source `96d59d2632657e5e281116c37a8bf837dcfd568c` passed 3/4 tasks; `cache-audit` exhausted 12 turns. Failed-run native rate was 110.524 t/s, and `stream-usage` regressed from 22.164 to 132.629 s. No promotion or unnecessary second round/replay. [Reviewed results](goals/2026-12-11-native-frontier-evidence.json); raw runs on amude: `~/strata-rd/native-frontier-20261211`. e12 cache6 was restored successfully.

**Cleanup expert screens completed on the unchanged ready ELF:** Front32+Coeff16 and separate Coeff16 each passed 3/4; `retry-debug` changed protected task files. Separate Front32 passed 4/4 at 118.512 t/s, but TTCR was 203.163 s versus e12's 137.668 s for the same round. None was promoted; no redundant state/350K or second-round work followed these quality/performance failures. Original-expert runtime 7a8 passed 4/4 at 115.307 t/s and 136.933 s. Separate HC W8A8 and GDN QKV W4A8 each failed 2/4 warm tasks; both are closed unchanged for release. Snapshot tap caching passed 4/4 but TTCR was 138.162 s: 2.386 s of snapshot saves erased its small decode gain. The next minimal candidate carries only the existing live tap ring, without checkpoint snapshots or copies.

The rejected Phase artifacts remain available: `~/strata/releases/gfx906-qwen4-phase-text-96d59d26-cache6-20261211-v1`; config: `~/strata/configs/qwen4-35b-a3b-q4km-pp4-phase-dflash2-96d59d26-cache6-20261211-v1.json`. Do not repeat this unchanged selection.

The frozen e12 and Phase configs still contain `--vision` for their original executables. A new cleanup-main ELF needs its own text-only config without that option and its own capture identity; keep the ready reference pairs intact.

Phase's historical **127.661 t/s / 8/8 / 381.099 s** is a cold reference. Cache6 own-state/rollback, actual350K jobs101/102 and the 43.5K–61.6K OpenCode loop are already complete. Do not rebuild its unchanged ELF or repeat those gates.

## Cleanup verification boundary

The cleaned source compiles and links both `strata` and `strata-poly` for gfx906. Host verification covers retained pack/profile/cache code, request bounds including UBSan, ISA/startup admission and actual-source commit/replay/STOP/capture fixtures. Serving tests: **939 passed, 5 asset-dependent skips**; tools: **253 passed, 3 tokenizer-asset skips**. The unchanged permanent AgentOps harness passed **32/32** real CPU Docker checks without skips.

Build source is preserved as `archive/reset-20261211/validated-cleanup-runtime`. Build flags, ELF hashes and detailed checks are in `/home/radneon/strata-rd/cleanup-runtime-20261211/validation.json`; logs and both executables remain beside it. Full host regression logs are consolidated on nc-lab at `~/.local/share/gcnstrata/evidence/reset-20261211-validation.log.gz`. This proves cleanup build/host closure, not new full-model hardware qualification; current source was not substituted into e12 or Phase.

## Remaining implementation context

Front32 + Coeff16 and selective 30-matrix GDN QKV W4A8 are in main. Current numerical screens are closed unchanged for release. Completed HC W8A8 and independent GDN admission remain in experimental source `7a8eb55b`, outside the minimal candidate. Original HC component T2/T3 improvements of 9.9%/15.5% did not establish full-model quality or gain. EP4 QSA rows2 WIP remains at `9469558c`. [The goal](goals/2026-12-09-qwen4-decode-frontier-gfx906.md) contains the next useful hypotheses.

Current e12 warm native profiling passed own output/prefix parity across clean/timing/clean. The clean warm rates were 116.648/116.625 t/s; 502 timed windows averaged 3.100 generated tokens, verifier 22.523 ms, draft 3.112 ms, commit/emit 0.881 ms and staging 0.088 ms. Raw evidence: `native-frontier-20261211/e12-native-warm-timing`. New actual warm 7a8 phase diagnostics (48 T2 and 48 T3 windows, all four owners, own outputs/prefix equal) measured mixer 6.984/8.043 ms, routed expert work 4.595/6.381 ms and HC 3.487/4.052 ms. Ten QSA layers cost about as much mixer time as thirty GDN layers. An extended QSA observer is included in the minimal carry candidate. The existing arithmetic-preserving router passed 4/4 at 117.507 t/s and 135.395 s. Input-matched native controls showed parallel commit 118.714 t/s versus 115.658/114.968 controls; MMVF rows tiling was not useful. These controls have not yet passed full-state/STOP qualification. Native roof is already known: ~77 TOPS INT4, 37.6 TOPS INT8, 18.9 TFLOPS FDOT2 per card. Prioritize verifier arithmetic and useful acceptance.

The host-built cleanup/new ELFs require GLIBC 2.43; the original GPU image contains 2.39. Compatible image `sha256:4506bd552794158aa2f5fc161f2250b700b5a79be66b17a1e18c77a2a2c47398` was built from the installed base with recorded host runtime libraries, without changing the cleanup ELF. Provenance is `native-frontier-20261211/runtime-image/provenance.json`. Keep historical e12/Phase pairs on their original image.

Closed unchanged paths: Phase+QSA output, Phase+FP32 router, full dense/HC/router composition, original-dense ablation, Tree+MICRO, linear carry, prior EP/TP and W4A8 GU-only. Vision/modality rebind/Resident Dual/host-one and legacy MTP1207 compatibility are retired requirements.

## Tools and retained evidence

- Native measurement: `bench/qwen4_decode/profile_native.py`; [invocation](../bench/qwen4_decode/PROFILE_NATIVE.md).
- Live tasks and own replay: unchanged `tools/agentops/harness.py`; [commands](../tools/agentops/README.md).
- Deployment: existing `~/strata/stratactl` and explicit selected Compose/config/ELF; [operations](OPERATIONS.md).
- Prefix-cache regression: existing `tools/qualification/prefix_cache.py`.
- Git historical evidence and WIP refs: [EVIDENCE](EVIDENCE.md). No unfinished kernel was merged merely to preserve it.
- nc-lab private historical packets: `~/.local/share/gcnstrata/evidence/reset-20261211-private.tar.gz`, with adjacent SHA/index. They are outside the active source tree.
- amude recovery, tensor census and cleanup record: `$ROOT/cleanup-reset-20261211.json`; raw campaign evidence and required release/model artifacts remain accessible.

Keep the permanent tasks/oracles unchanged. Native arithmetic divergence is allowed; own deterministic semantics, coherent speculation, real task quality, long context and prefix reuse are required. Commit completed work directly through clean, pushed `main`. Performance execution is active: qualify minimal live tap carry and useful dataflow selectors, then continue measured QSA work and the new pure-G16 bulk-prefill implementation. Production remains e12 until a candidate completes the required gates.
