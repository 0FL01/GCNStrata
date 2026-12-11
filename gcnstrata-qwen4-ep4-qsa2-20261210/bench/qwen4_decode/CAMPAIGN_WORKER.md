# Concurrent component campaigns

`campaign_worker.py` runs inside an already admitted, hash-bound installed
lease. It neither acquires the outer lease nor selects, stops or restarts
production. Stage it with `campaign_resources.py` in a **fresh** campaign,
pin both files, and launch the worker through that campaign's bound lease:

```sh
python3 -u campaign_worker.py --base /absolute/campaign \
  --lease-plan /absolute/campaign/lease-plan.private.json \
  --lease-plan-sha256 EXACT_SHA256
```

The worker validates the selected binding and both inherited exclusive lock
descriptors. The installed lease retains its current selection/recovery
contract. Historical campaigns and their pins remain immutable. The default
campaign deadline is 3300 seconds, with a 45-second termination grace; both
have bounded command-line controls.

## Jobs and resource admission

Publish each `jobs/NAME.json` atomically. Names used as dependencies contain
letters, digits, underscores or hyphens. Preserve submitted bytes. For example:

```json
{
  "argv": ["python3", "/absolute/packet/run_kquant_component.py", "--device", "2", "..."],
  "cwd": "/absolute/campaign",
  "timeout_seconds": 600,
  "resources": {"gpus": [2], "exclusive": false},
  "depends_on": ["001-target-pin"]
}
```

The shown `...` is explanatory; real commands must include the complete
hash-bound component arguments. `cwd` must stay within the campaign.

- An omitted `resources` field preserves legacy behavior: all four GPUs,
  exclusive. Use it for PP4/EP4, full AgentOps, target pinning and decisive
  uncontended timing.
- Explicit disjoint physical `gpus` sets overlap: four single-card jobs or
  pairs `[0,1]` and `[2,3]`. Jobs that share a GPU wait. Earlier blocked jobs
  reserve queue priority for their devices; an exclusive job is a queue barrier.
- `gpus: []` is an explicit CPU-only job. Its native GPU visibility is empty.
- Optional `resources.labels` reserve named shared resources, such as a build
  directory or a host-memory-heavy preparation lane. Equal labels cannot
  overlap. `--max-parallel` bounds total active jobs (default 8).
- `depends_on` requires completed success. A failed/timed-out/unclean parent
  prevents its dependents from running; independent jobs continue.
- `pins` maps file paths to SHA256 hashes, verified immediately before launch.
  Legacy `script_sha256` is checked against an explicit `script` path or the
  script resolved from the Python argv. Include the explicit path when argv
  uses interpreter options taking arguments. These supplement outer lease pins.

The worker sets `ROCR_VISIBLE_DEVICES` to the physical set and
`HIP_VISIBLE_DEVICES` to its consecutive logical indices. A one-device native
probe therefore uses **logical device 0**, even when assigned physical card 2.
It also supplies `QWEN4_CAMPAIGN_BASE` and `QWEN4_CAMPAIGN_JOB` to its direct
command. These reserved variables cannot be overridden through job `env`.
Children are held behind a pipe until their PID/start-time and resource
reservation have been published atomically.

## KFD ownership and existing wrappers

Concurrent jobs must launch **native host processes** whose ancestry remains
under the job. Docker's engine is a descendant of its daemon/shim, not of its
`docker` client; this module does not claim container ownership. Keep existing
Docker/full-engine jobs exclusive. The worker allows these legacy jobs because
no peer job is admitted while one runs and the next admission still requires
all holders to have drained.

The updated `run_kquant_component.py` already launches a native host ELF with
its pinned `ldd` closure. Its original lease, target, fixture, provider and
numeric gates remain active. Within the pool it calls
`campaign_kfd([physical_device])` before its arm, and the same function with
`timeout=45` after owned cleanup. This requires its own reservation to be empty
while permitting only live descendants of active, disjoint peer jobs. Outside
the pool it retains the original globally-empty KFD checks. Fresh component
packets must include/pin `campaign_resources.py`; old pinned packets are not
silently modified.

Other native wrappers can use this same admission after validating their
installed lease and immutable inputs. A missing/stale process start-time,
unknown KFD holder, CPU-only job opening KFD or resource mismatch fails closed.
The worker never terminates an unknown holder. Device masks and a registry
are scheduling controls for trusted research jobs, not isolation from hostile
commands; a wrapper must not replace its assigned mask with a broader set.

## Completion, failures and evidence

`finish` stops new admission and drains already active jobs. A signal or the
campaign deadline terminates all owned process groups. Tracked descendants
that create new sessions are signalled through PID/start-time-validated pidfds.
Timeout cleanup holds the reservation until known descendants have exited;
cleanup that cannot finish is a worker error with explicit unresolved jobs.
Unknown/unreaped KFD holders prevent clean recovery. The outer lease remains
responsible for its final empty-KFD and selected-service recovery gates.

Each job retains immutable-input SHA, resource set, PID/start-time, start/end
times, bounded timeout, output log and return status. `worker.active.json`
is the atomic live ownership registry; `worker.started.json` and
`worker.finished.json` bound the campaign. Do not equate overlapping job
timestamps with overlapping device execution: collect KFD/queue or device
utilization samples and native probe receipts for the live four-card proof.
Concurrent screening shares host/PCIe/thermal resources. Compare matched arms
on the same physical device, and reconfirm deployment-critical timings in an
exclusive window. Aggregate component throughput is not model single-stream TG.

## Host validation

```sh
python3 -m unittest discover -s bench/qwen4_decode -p test_campaign_worker.py -v
python3 -m unittest discover -s bench/qwen4_decode -p test_run_kquant_component.py -v
```

Scheduler/process tests cover actual four-process overlap and physical masks,
disjoint pair overlap, conflicts, legacy exclusivity, failed dependencies,
deadline/finish semantics, detached-child cleanup, immutable script pins,
malformed resources and unknown/stale KFD ownership. Retained Kquant admission
tests remain active. These are CPU/host evidence; the real GPU concurrency
gate remains separate.
