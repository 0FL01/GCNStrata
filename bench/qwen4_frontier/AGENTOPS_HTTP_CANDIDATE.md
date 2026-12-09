# Isolated candidate HTTP task qualification

This wrapper qualifies a native candidate with the existing permanent
[AgentOps harness](../../tools/agentops/README.md). It does not change that
harness, its oracle, task workspaces, budgets or renderer. Its inputs are a
completed frozen reference window and an explicitly admitted candidate. All
operational paths, SSH routing and private identities remain outside the public
repository.

## Scope and ownership

`agentops_http_candidate.py prepare` only stages and hashes files. The remote
`serve` action requires the packet as its working directory, both inherited
installed lock descriptors (including an exclusive FLOCK in each open file
description's Linux fdinfo), the admitted lease marker, stopped production and
empty KFD. It creates one labelled candidate container and its own Compose
network. It removes only resources whose names, ownership labels and recorded
IDs match. The supervisor owns only its SSH forward and harness children.

The caller supplies a separately reviewed maintenance lease. That lease alone
checks the selected preset, takes both installed locks, stops the selected
service and restores its pinned identity. The wrapper has no select/start/stop
operation for production. An API-only reference lease that leaves production
running is not a candidate maintenance lease.

The prepared Compose file retains the selected image, authentication binding,
frontend, tokenizer, model mounts, devices and other settings. Its deliberate
changes are the owned name/labels, immutable image ID, loopback-only candidate
port, restart policy, candidate ELF/config mounts and read-only bind flags.
Every host bind is read-only and uses `create_host_path: false`, so a missing
source fails instead of creating a directory on the host. Model-chosen tool actions still run only in
the separately qualified CPU sandbox, with no network, secrets or writable
host bind. The inference container is never a tool execution sandbox.

The candidate configuration must equal the selected configuration except for
an explicit dictionary of newly added kernel environment controls. Existing
controls, model/tokenizer/template paths, context, precision, cache and
scheduling policy cannot change through this wrapper. A different experiment
requires a separately reviewed wrapper contract.

## Required admission inputs

The private recipe has `schema: 1` and
`kind: "agentops-candidate-http-recipe"`. Required fields are:

- `host`, a distinct loopback `port`, and `harness_implementation_sha256`.
- `production`: selected container, project directory, approved Compose
  credential environment-file path, full source commit, immutable image ID,
  model name, and `{path, sha256}` pins for Compose, configuration, native ELF
  and installed controller. Configuration also declares its actual
  `container_path`.
- `candidate`: full source commit, `{path, sha256}` pins for configuration,
  native ELF, build receipt and native qualification receipt, plus the explicit
  `environment_delta` dictionary. The native receipt must carry `status: PASS`,
  `source_commit` and `elf_sha256`. This is the owner's source-bound admission
  attestation; the wrapper does not replace the native numerical, state,
  residency, capacity or decode gates that produced it.
- Both installed lock paths with their inherited descriptors, exactly 8 and 9.
- `{path, sha256}` pins for the admitted lease and actual selected renderer
  admission receipt. The latter includes the actual renderer/tokenizer file
  maps, template, settings, context and shared defaults.
- Exact current `render.py` and `common.py` helper pins, plus nonempty
  `external_pins` for installed frontend/dependency files admitted by the owner.

Paths are absolute. No credential contents belong in the recipe. Preparation
reads pinned static inputs; Compose alone reads its approved credential file.
The supervisor reads the already selected container's API credential into
memory immediately before the maintenance window and passes it only to the
trusted harness process environment. It is absent from guest environments,
argv, control messages and receipts. Rendered Compose/environment objects are
checked in memory and never written.

On the execution host, before any maintenance action:

```sh
python3 agentops_http_candidate.py prepare --recipe /private/recipe.json --out /private/fresh-packet
```

Preparation refuses an existing packet and any packet under the production
selection tree. Preserve the resulting manifest and its reported SHA locally
for the supervisor. No runtime identity has a default or a guessed hash.

The private supervisor plan has `schema: 1` and
`kind: "agentops-candidate-window-plan"`, with:

- The admitted `ssh.argv` array and `ssh.host`, remote packet directory, and a
  `{path, sha256}` pin for the copied prepared manifest.
- `harness.directory`, its exact `implementation_sha256`, and the matching
  `{path, sha256}` CPU qualification receipt.
- `reference.directory` and the frozen SHA map for `receipt.json`,
  `run_window.py`, both live `run.json` files, the first live private replay
  package and its completed exact replay `run.json`. This is the default
  `selected-window-v1` reference form.
- The full `wrapper_source_commit` containing these wrapper sources. The
  supervisor must run from its committed checkout; it compares each wrapper's
  bytes with that commit before contacting the execution host.

After the owner has reviewed the packet and scheduled an exclusive window:

```sh
python3 agentops_http_window.py --plan /private/window-plan.json --out /private/fresh-results
```

The SSH payload uses a base64-encoded Python program so remote login-shell
escape rules cannot reinterpret Python literals. This only transports the
fixed owner-reviewed argument vector; it does not discover credentials or
relax the lease.

### Referencing a completed candidate window

An explicit `reference.kind: "candidate-window-v1"` admits a previously
completed, qualified candidate window as the next baseline. It requires a
different complete file set: `receipt.private.json`, both live `run.json`
files, `replay-r0/run.json`, `baseline-input-witness.private.json`,
`candidate-input-witness.private.json` and
`candidate-witness-binding.private.json`. All files have explicit SHA pins.
Both live runs must have succeeded, the replay must be exact, both lease and
owned cleanup must have completed, and the prior selected service must have
returned with its authenticated healthy idle profile. The original supervisor
file and its source commit are also bound through `reference.supervisor`.

This form separates the live baseline from the exact replay package. The
required `reference.replay_package` pin names the bytes that the baseline's
`replay-r0` actually executed. It must match the prior window's frozen package
hash, replay record and actual renderer witnesses. A new package generated by
the prior live run can contain different tool-call IDs; those bytes cannot
replace the previously executed package. Neither package is normalized or
rewritten. Live TTCR is compared with the prior live runs, while exact replay
is compared with the prior execution of the explicitly pinned package.

New completed receipts include `executed_replay_package` with the SHA and
actual request count checked against the finished replay. Subsequent windows
admit that explicit field and its matching reference scope. The legacy fallback
is limited to the original complete selected-window reference file set; a new
candidate-reference receipt without its execution pin is refused. A nonempty
receipt error list also refuses admission even if other labels still say PASS.

An exact ELF bridge is required when the measured source commit subsequently
received a canonical public source identity. `reference.source_bridge` and
`reference.public_build` bind the original measured commit, public commit,
tree/archive, build receipt, ELF bytes and identical ELF SHA. The bridge must
explicitly disclaim new hardware qualification and rewriting old receipts.
The supervisor retains `reference_identity` as measured and separately records
`selected_reference_identity`; only the latter must equal the current recovery
production identity. An ELF or configuration change is not admitted by this
source-identity bridge.

## Evidence and execution contract

The reference must be complete, explicitly cleaned up, use the qualified
harness and pinned task image, and contain all four task families in order:
`stream-usage`, `admission`, `cache-audit`, `retry-debug`. Sampling is greedy,
seed 1234 and explicit `reasoning_effort: low`. Matched task limits are 12
turns, 24 tools, 4096 completion tokens per request, 16384 total output tokens,
300 seconds per task, 180 per request and 20 per tool. A reference with a
semantic task failure can be retained in the original selected-window form,
but incomplete accounting cannot be admitted as a comparison baseline. The
completed-candidate reference form requires all eight prior live tasks to have
succeeded and the prior window's exact replay qualification to have passed.

Before stopping production, a read-only source-bound CPU witness renders the
explicitly selected frozen replay requests inside the selected container. It uses
the current unmodified `render.py`, the actual `/src` modules and selected
configuration/tokenizer. File sets and hashes are checked before and after,
module origins must match `/src`, and each token count must equal the recorded
HTTP input count. Only an owned temporary directory is written inside the
container; rendering starts no native process and issues no completion.

Once the outer lease starts the candidate, the worker proves its actual native
PID/start time, mounted and live ELF hashes, selected config hash, resolved
argv, relevant native environment, idle/authenticated HTTP status, full expert
slots and 350K context. It rejects tracing/capture/debug controls. The native
argv must match production; after removing only the declared new kernel
controls, the filtered environment hash must match production too. The harness
policy fields, including `pipeline_windows`, must agree. Source commit and
ELF are separate recorded identities.

The same CPU renderer witness is then obtained inside the candidate. Both
arms must have identical renderer identities and request-ordered token-ID
hashes and counts. This is a CPU rendering witness tied to the actual running
service; it is not a native input-buffer dump. The old reference receipts are
never rewritten to attach a later witness.

The supervisor runs two live repetitions and exact replay of the admitted
frozen request package. Each live action remains model-chosen and the original
independent oracle decides semantic success. Replay executes no tools and
reports no TTCR. The candidate replay includes its own source-bound input
witness; the separate paired witness record proves matched baseline/candidate
inputs even when the old baseline replay had no witness field.

Each task failure and timeout remains explicit. Protocol or incomplete-count
failures stop further inference. Semantic failures still permit independent
cases and exact replay to finish. Live aggregate speed is withheld unless all
tasks succeeded in both arms; replay aggregate speed is withheld on any
output/counter/cache-work mismatch. Completed resource cleanup is not a claim
that numerical or task qualification passed.

The worker's startup limit is 900 seconds and its READY hold is 5700 seconds.
The supervisor bounds each four-task live child to 1500 seconds (1200 seconds
of task budgets plus process/setup allowance) and replay to 1800. CPU witness
actions are separately bounded and occur outside live TTCR measurements. The
owner's extended lease may use 7200 seconds with a 120-second kill grace, only
as a new copy whose sole diff from the admitted lease is that timeout line.
The original lease and all pin/recovery checks remain unchanged.

Lease and forward liveness are monitored during each child. A deadline or lost
lease/forward sends SIGTERM to that owned child and permits 90 seconds for its
normal sandbox cleanup. Both lease output streams are drained so pipe pressure
cannot block the worker. Postflight verifies owned candidate/network removal,
lease completion, original selected source/config/ELF/profile recovery and
unchanged NC sandbox resource sets. A new production PID after maintenance is
expected; any different profile or selected identity fails the window.

## Validation limits

The CPU tests use synthetic metadata and real short-lived child processes to
exercise recipe/config admission, readonly loopback Compose transformation,
ownership/refusal behavior, exact input witness comparisons, immutable
reference parsing and child interruption cleanup. They never invoke Docker,
SSH, a model API, a compiler or a GPU. These tests establish wrapper behavior
only. Actual candidate startup, native parity, timing and recovery require the
owner's separately scheduled hardware window.
