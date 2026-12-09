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
  package and its completed exact replay `run.json`.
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

## Evidence and execution contract

The reference must be complete, explicitly cleaned up, use the qualified
harness and pinned task image, and contain all four task families in order:
`stream-usage`, `admission`, `cache-audit`, `retry-debug`. Sampling is greedy,
seed 1234 and explicit `reasoning_effort: low`. Matched task limits are 12
turns, 24 tools, 4096 completion tokens per request, 16384 total output tokens,
300 seconds per task, 180 per request and 20 per tool. A reference with a
semantic task failure can be retained, but incomplete accounting cannot be
admitted as a comparison baseline.

Before stopping production, a read-only source-bound CPU witness renders the
frozen first live reference requests inside the selected container. It uses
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

The supervisor runs two live repetitions and exact replay of the frozen first
reference repetition. Each live action remains model-chosen and the original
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
