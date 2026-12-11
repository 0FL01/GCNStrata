# Deployment and recovery

The installed control plane on amude is `/home/radneon/strata/stratactl`. Source HEAD, the running e12 executable and the ready Phase executable are separate identities. [The compact goal](goals/2026-12-09-qwen4-decode-frontier-gfx906.md) records their measured qualifications.

## Verified recovery, 2026-12-11

The abandoned `$ROOT/native-text-direct-2aaa5be0-v1/window-02` worker was terminated through its existing shutdown path. Its restore trap restored e12 cache6; `worker.finished.json` has no unresolved/pending jobs or error and `lease.exit` is zero. No new recovery controller was created.

Recovery evidence on amude is `/home/radneon/strata-rd/qwen4-decode-frontier-20261209/cleanup-reset-20261211.json`. Recovery checks (warm smoke at 17:18:41 UTC+3; final independent service observation at 17:46:47) found:
- `strata-api` healthy and model loaded, no in-flight request.
- e12 ELF SHA-256 `ae46a9d6372bee221386f938dc46f307a98de05d9615572ee2b55b408291d0b2`.
- Actual cache6 / period16384 / conversation-cache0 process arguments.
- A normal append-only HTTP continuation reused **1574 of 1593 prompt tokens (98.8073%)** and both requests completed successfully.
- The lab worker/lease was gone and GPU locks were free; only production held KFD.

This short recovery smoke establishes functioning continuation, not a new AgentOps throughput result. The historical actual OpenCode 98.3% result and warm 8/8 baseline retain their separate identities.

## Current artifacts

Production config: `~/strata/configs/qwen4-35b-a3b-q4km-pp4-dflash-micro-min2-e12e899-cache6-20261211-v1.json`.

Production executable: `~/strata/releases/gfx906-qwen4-decode-micro-min2-mtp1207-e12e899-20261210-v1/strata`. The old directory name does not make MTP1207 an obligation of the new text runtime.

Phase candidate: `~/strata/releases/gfx906-qwen4-phase-text-96d59d26-cache6-20261211-v1`; config: `~/strata/configs/qwen4-35b-a3b-q4km-pp4-phase-dflash2-96d59d26-cache6-20261211-v1.json`. Its direct warm screen passed only 3/4 tasks on 2026-12-11; it was not promoted. e12 cache6 recovery returned zero and passed the installed authenticated smoke. [Reviewed result](goals/2026-12-11-native-frontier-evidence.json).

Installed production frontend is bind-mounted from `~/strata-rd/qwen4-baseline-gfx906-20261208/serve` and `tools`. Preserve these live consumers when cleaning old source directories. Current repository source is not silently substituted into that release.

Cleanup expert screens used unchanged ELF `b92dd7ea4a53f4a63f34c700c3d1c53046074fe86812c235d900b5f6a7a9741d`, separate text-only configs and compatible runtime image `sha256:4506bd552794158aa2f5fc161f2250b700b5a79be66b17a1e18c77a2a2c47398`. Front32+Coeff16 and Coeff16 failed task boundaries; Front32 passed 4/4 but regressed TTCR. No selection changed. The installed e12 start/recovery checks passed after both windows. New image provenance is `~/strata-rd/native-frontier-20261211/runtime-image/provenance.json`; it supplies GLIBC 2.43 required by the host-built ELF, retaining the original GPU image base. The original production image/config/ELF remain paired.

Original-expert source `7a8eb55b` / ELF `de1d2e62d282e0f118f925358ef5f3735c70ead78015de470ab4c7c19bd170a2` was evaluated using isolated localhost:18122 candidate endpoints. Original, snapshot tap and arithmetic-preserving router modes each passed 4/4; HC W8A8 and GDN QKV W4A8 each failed 2/4. No production selection changed. All completed windows, including native dataflow controls, restored e12 through the installed lifecycle with recovery exit zero. The active minimal candidate is a different source/ELF and must keep its own identity.

## One installed lifecycle route

```sh
cd /home/radneon/strata
./stratactl status
./stratactl start
./stratactl logs
```

`logs -f` follows logs. For a bounded read, use `docker logs --tail 100 strata-api`. `stratactl` also provides `stop`, `restart` and `rollback /absolute/path/to/compose.backup.yaml`. It has no `--config` selection command.

Selection is explicit in the existing `compose.yaml`: the API command names `/src/configs/<config>.json` and the executable bind maps the qualified release ELF to `/qualified-strata`. Preserve a known cache-enabled Compose rollback, bind the qualified candidate config/ELF, then use `stratactl start` or the existing restart route. Start verifies loaded/healthy service and authenticated inference. The unchanged Phase cache6 candidate failed warm task quality and is not an eligible selection.

A normal serving or rollback config must retain `--prompt-cache 6 --prompt-cache-every 16384 --conversation-cache-mib 0`. The installed cache preflight rejects historical cache0 production configs. Verify actual process arguments and [warm prefix behavior](PREFIX_CACHE_QUALIFICATION.md) after changing or recovering a selection.

## Qualifications and shared hardware

Use `tools/agentops/harness.py` against an already owned candidate endpoint. It does not launch a server or acquire a GPU lease. Do not route a host request through a Docker proxy that the maintenance OUTPUT rules reject; the historical reset is an infrastructure failure, not model quality. A permitted container-local endpoint or owned SSH/raw TCP route must pass a real HTTP readiness check before task execution.

Observe active requests and process ownership before a stop. A zero-queue snapshot is not a drain. Close owned jobs, release their resources and restore the cache-enabled selection; do not kill foreign GPU holders.

The retained repository `deploy/healthcheck.py` and `logs.sh` have installed external consumers. Keep these paths or migrate those consumers explicitly. Credentials remain private; the current access-note reference is in [HANDOVER](HANDOVER.md).
