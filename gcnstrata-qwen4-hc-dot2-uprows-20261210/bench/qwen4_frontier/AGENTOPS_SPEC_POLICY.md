# Exact AgentOps qualification across the DFlash2 policy transition

The qualified `tools/agentops` harness remains byte-identical. The existing
candidate owner wrapper accepts an optional `candidate.speculative_policy`:

```json
{
  "kind": "qwen4-dflash2-adaptive-v1",
  "drafter": {"path": "/absolute/qwen4-dflash2-Q4_0.gguf", "sha256": "Q4_PACK_SHA256"},
  "companions": {
    "Q8_0": {"path": "/absolute/qwen4-dflash2-Q8_0.gguf", "sha256": "Q8_PACK_SHA256"},
    "BF16": {"path": "/absolute/qwen4-dflash2-BF16.gguf", "sha256": "BF16_PACK_SHA256"}
  }
}
```

`candidate.environment_delta` must exactly equal the six added DFlash controls
returned by `agentops_spec_policy.config_transition`. The transition removes
the qualified four MTP controls and MTP path/window, changes spec4 to spec8,
and requires mixed precision, q8 target head, fast1 and adaptive T0. All other
config fields must be identical. No profiling/capture/replay/record controls
are admitted in the HTTP profile.

The native `mixed` loader derives both companion filenames from the main
`Q4_0.gguf` path. It opens and validates all three files: Q8 supplies sensitive
projections, BF16 supplies the selector codebooks, and Q4 supplies the other
weights. The packet requires all three original pack hashes and adds three
read-only file binds at exactly these aliases. The dependency pins are checked
with the other immutable artifacts before execution and recovery. It preserves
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

## Startup dependency correction

The first HTTP preparation bound only the main Q4 file. Native qualification
had bound the original artifact directory, so its successful runs did include
both companions. The retained v4 container stderr established the precise
HTTP startup failure: the mixed loader could not open the Q8 sibling. Source
inspection also established the mandatory BF16 sibling. The v5 correction
binds all three files from the original pack receipts; it changes neither the
qualified engine ELF nor its runtime config. Earlier failed windows remain
unchanged. The bounded private container-log collector runs before cleanup,
including for exited containers, with exact ownership checks.

The original native state receipt predates the explicit companion fields. It
is accepted only when its existing kind/main-pack pin matches and its plan
proves a bind of that exact pack directory. The source, ELF, config and
three-arm state requirements remain unchanged. The original pack generation
receipts establish the companion hashes used by the complete HTTP closure;
the historical state receipt is retained byte for byte.

A CPU check of the same native GGUF reader, metadata validation and tensor
mapping under the declared container binds should reject the old incomplete
closure and admit the complete closure. It does not execute HIP, replace the
subsequent live startup gate, or claim a hardware performance result.
