# Operations and baseline identities

Source HEAD, a historical qualification and a running deployment are different identities. This page records the relevant observations for the cleanup and the operational dependencies that remain in the source tree. It is not a portable launch preset.

## Observed Qwen deployment, 2026-12-08

The four-gfx906 service was running Qwen3.8-Flash-Next UD-Q3_K_XL Dynamic 3.1 Stock T1, native R3 source `d3d6d78cf139495a93c4ebeeaf8a603375d0d8ae`, with executable SHA-256:

```text
322c3e3c597d328f0bc63b1514c237d52793909243270e55f873e93eae685188
```

At 16:08 UTC, the actual inspected container command selected `qwen38-ud31-stock-t1-known-d3d6d78c-vision-20261208.json`, SHA-256:

```text
15523df606dc250c9e17a5eace1300ea324f1ffe33c7555ab097cfcdaf0d19b5
```

That configuration has four layer owners (`10,23,36`), pipeline windows 2, INT8 KV, prompt chunk 4096, MTP speculation 6 with window 16384, mmap PLE/expert storage and a configured maximum context of 393216. The historical qualification established workloads through 262144; the larger configured limit is not evidence that it passed. The old B3 Q4_0 API alias does not identify these weights.

The configuration also includes a CPU vision encoder, 16 threads and a 1024-token image limit. The encoder ELF SHA-256 is `eabb8bfbb49f725cd323905ae7229fefdd796ae4fb64defd3ad5f30c4a2d62cf`. Its projector metadata identifies architecture `clip` and `qwen3vl_merger`; the projector is a sidecar, not an admitted target family.

The selected target contains mixed formats across experts, dense tensors and PLE. In particular its Q6_K, Q8_0, F32, IQ4_XS, BF16, Q5_0, IQ2_S, IQ3_XXS, IQ4_NL and fork-specific Q2_0 consumers cannot be replaced by a filename-level “Q3” assumption. Its first shard is metadata-only. Full per-role metadata and resolved configuration are in the [cleanup context pack](EVIDENCE.md), with the newer vision selection identified above.

The read-only observations saw both an active request and an idle sample. Neither observation acquired a lease or ran a candidate. The older R3 guard binds a different config identity; a new experiment must bind the actual selected configuration instead of weakening that check.

## Historical Inkling qualification

The retained Inkling V8 R3 configuration refers to source `bd13ef75708dfa70cf27561d37ce682583db0870` and executable SHA-256:

```text
63c079c4b92afa476aadd09cc066abfefcd36e31e2028d57cf2804a26135c8da
```

It is a stored qualification profile, not the current selected service. Its target metadata is `inkling2_loop` with mixed Q4_0, Q4_1, Q6_K, Q8_0 and F32 tensors. The DFlash2 sidecar is also mixed-precision. The profile uses target TP2, DualTP work on the other GPU pair, resident experts, distributed head with fallbacks, Q8_0 KV, context 262144, prompt batch 2048 and draft maximum 3. The [V8 qualification summary](../bench/results/2026-11-27-gfx906-inkling2-v8/README.md) and its original manifests define the full conditions.

Qualify stored executable → current source → candidate separately when a change affects either engine. Current source may contain research paths absent from the stored executable.

## Operational source consumers

The installed control plane has its own selected configuration, compose file, release directory and recovery tools. See its [runbook](https://github.com/0FL01/strata-mi50-lain/blob/master/docs/RUNBOOK.md). Retiring historical root launch scripts from this repository does not replace those installed files.

Two repository paths have confirmed external consumers and remain protected:

- `deploy/healthcheck.py` is invoked as `/src/deploy/healthcheck.py` by the actual Docker healthcheck.
- `logs.sh` is called by the external `stratactl logs` operation.

A clean-tree search alone would miss these dependencies. Change their paths only with an explicit consumer migration and verified health/log behavior.

## Safe candidate qualification

Prepare an isolated source/build and record every runtime library and executable identity. Before shared-device work, use the installed lease/guard/recovery contract and verify the actual selected source, ELF, config, model and health. The installed control plane explicitly requires clients to be paused: its zero-queue and zero-connection checks are snapshots, not an atomic drain. The selected server's SIGTERM path stops accepting requests and then closes the engine without waiting for active handlers to finish. A CPU experiment using that exact shutdown function confirmed the ordering. An idle sample alone therefore cannot admit a safe maintenance stop.

An admitted lease may stop an idle service and recover the same selection after owned jobs exit and KFD is empty. It must not change production selection, bypass stale bindings, kill foreign holders or interrupt active requests. During the RECON phase, client quiescence was not established and no GPU experiment or production lifecycle action was performed. Subsequent implementation qualification used the user's confirmed client pause, fresh identity checks and guarded leases. Candidate jobs ran from isolated, hash-bound packets, followed by recovery of the original selection. These execution receipts are separate from the RECON context pack and define the tested source/ELF, completed gates, failures and recovery; this page does not assert that every final gate has passed.

For scheduling, allocation and session changes, gates include deterministic raw IDs, STOP and subsequent reset, cold and reused cache, speculation and affected adaptive placement. Native Qwen emits committed state hashes across physical owners for completed requests and for STOP during decode. STOP during prefill emits no state frame. A raw protocol observer must drain each request through the ordered stderr summary after all STATE records before assigning the next frame; cancellation still needs a subsequent reset/continuation gate. Inkling has no equivalent full-state hash observer in the retained protocol: raw IDs, resume/reuse and speculation counters must not be described as a full-state hash.

SAVE/RESTORE gates must match the admitted profile. Native Qwen refuses disk sessions with `--layer-split`; strata-poly always reports that it keeps no disk sessions. Test these refusals and in-memory park/restore on the actual four-GPU profiles. A native disk round-trip needs its own separately qualified, non-split profile; it cannot be claimed from the four-GPU comparison. A different arithmetic order, quantization, placement or drafter likewise defines a different comparison. CPU-only build success and synthetic host tests do not discharge device gates.

Keep active KNOWN PP4, role-view, memory-tail and C2/C3 direct-HIP phase-heap research bound to its own receipts. The C2/C3 candidates remain external research patches; this cleanup neither integrates nor qualifies them. Retiring the legacy native VMM wrapper does not retire those independent candidates or establish their correctness.
