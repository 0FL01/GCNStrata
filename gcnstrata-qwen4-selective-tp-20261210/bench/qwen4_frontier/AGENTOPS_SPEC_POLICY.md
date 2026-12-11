# Exact AgentOps qualification across the DFlash2 policy transition

The qualified `tools/agentops` harness remains byte-identical. The existing
candidate owner wrapper accepts an optional `candidate.speculative_policy`:

```json
{
  "kind": "qwen4-dflash2-adaptive-v1",
  "drafter": {"path": "/absolute/qwen4-dflash2-Q4_0.gguf", "sha256": "PACK_SHA256"}
}
```

`candidate.environment_delta` must exactly equal the six added DFlash controls
returned by `agentops_spec_policy.config_transition`. The transition removes
the qualified four MTP controls and MTP path/window, changes spec4 to spec8,
and requires mixed precision, q8 target head, fast1 and adaptive T0. All other
config fields must be identical. No profiling/capture/replay/record controls
are admitted in the HTTP profile.

The packet adds one read-only bind for the pinned drafter GGUF. It preserves
the existing authenticated service, loopback-only port, immutable image and
frontend/tokenizer, installed lock checks, owner labels, cleanup and outer
lease recovery. The actual live process must match the resolved candidate
configuration. Its inverse declared profile must reproduce the selected
baseline argv/environment hashes; observed INFO differs only at spec4 -> 8.

`candidate.native_qualification` must pin a successful `qualify_spec.py`
state receipt for the same candidate source, ELF, config and drafter policy,
including the separate forced-rejection arm. The clean 64K/capacity modes
remain separate mandatory production gates, so their timings cannot be
confused with the diagnostic state run.

## Reference and execution

Use the completed final-combined feedback-v4 candidate window as the baseline,
its original seven reference files, unchanged replay package and frozen
supervisor. When its measured source is already the canonical source, use
`reference.canonical_build` pointing to the original
`FINAL_COMBINED_NATIVE_BUILD_PASS` receipt. This requires exact source/ELF
binding and does not invent or relabel a rebuild bridge. The old bridge form
continues to work for older measured private-source references.

The owner prepares a fresh current-selection recipe and new recovery lease.
Do not reuse the old HC/final lease pins or an expired lock owner. The concrete
invocations remain:

```sh
python3 bench/qwen4_frontier/agentops_http_candidate.py prepare --recipe /absolute/recipe.private.json --out /absolute/fresh-packet
python3 bench/qwen4_frontier/agentops_http_window.py --plan /absolute/window-plan.private.json --out /absolute/fresh-window
```

Prepare runs on the GPU host but performs CPU staging only. The supervisor
runs on nc-lab. The plan pins the prepared manifest, current wrapper source
commit, unchanged harness implementation/CPU qualification, explicit SSH
route and the reference descriptor. The supervisor executes two actual live
task suites and then the same 28 frozen HTTP requests, in one serial stream.

The raw harness may report `MISMATCH` for replay because its retained
`counters_exact` includes draft accepted/offered. The companion comparator
does not rewrite that receipt. It independently requires matching HTTP bytes,
request order, CPU-rendered token IDs, canonical output, finish, usage,
fresh/reused tokens and actual engine-generated tokens. Only draft A/O may
differ; both values remain in evidence. Pooled TG is recomputed by the existing
harness aggregate function. Both actual live suites must pass all tasks;
TTCR remains measured by their independent task acceptance checks.

Deploy only after state/rollback, both live suites, exact target-work replay,
clean 64K and capacity gates pass for the chosen ELF. If another compile is
chosen, repeat the clean native actual28 and these gates against that ELF.
Publish code/evidence, bind the release to source/ELF/config/pack, and let the
owner perform the authorized selected-profile change. Verify the deployed
process identities and run the same HTTP witness/replay against the selected
service before treating it as the next production baseline.
