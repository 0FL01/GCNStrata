# Installed native prefix-cache qualification

The December 2026 Qwen4 production regression inherited `--prompt-cache 0` from
cold benchmarking. A configuration diff is insufficient closure: the selected
native process and the actual HTTP continuation must both prove caching works.

`tools/qualification/prefix_cache.py` is a standalone deployment gate. It does
not alter the frozen AgentOps harness identity, start or stop an engine, acquire
a lease, reset caches, execute tools, or change historical cold receipts. Run it
inside the already admitted, isolated serving window, in the process namespace
where the actual native PID and installed source/tokenizer paths are visible.

For a clean production window, capture the ordinary native stderr continuously.
One completed native summary is sufficient when joined to the exclusive HTTP
window, renderer and before/after metrics; the gate records this explicitly as
`completed-summary-only`, without inventing a selected-source or live-LCP trace.
Duplicate/missing summaries, changed processes and concurrent HTTP requests fail.
Generation counts as well as prompt/cache counts and durations must agree.

For an optional diagnostic window, enable `STRATA_TRACE=1` in the explicitly bound profile
and continuously capture native stderr into a file. This request/checkpoint
observer already exists in e12; no candidate ELF rebuild is needed.
The log must receive each complete native summary promptly, not a later batch
export. Retain its identity with the serving profile. Clean warm timing should
use a separately bound window without the diagnostic observers.

The older `STRATA_PP4_SNAPSHOT_TRACE=1` observer is gated on 48 layers and an
enabled parking budget in e12. It does **not** emit direct prefix-decision traces
for the 40-layer Qwen4 profile. The gate joins request/completed-summary frames in
that case and explicitly stores unobserved native live-LCP/source fields as null.
Where direct prefix tracing is supported, it also joins and verifies that decision.
Do not enable a host parking budget or rebuild a prepared candidate just to make
an inapplicable observer print.

First verify the installed process, using its native `--serve` PID:

```sh
python3 tools/qualification/prefix_cache.py \
  --config /selected/production.json --pid NATIVE_PID --check-only
```

The command reads `/proc/PID/cmdline`, process start time and actual executable
SHA-256. It rejects cache0 even if a different source JSON says cache6, checks the
selected checkpoint count/spacing/parking budget against that process, and
requires the production profile. The output contains operational paths and
belongs with private deployment provenance.

Replay a freshly captured real long tool conversation through HTTP:

```sh
python3 tools/qualification/prefix_cache.py \
  --source-root /installed/source --config /selected/production.json \
  --pid NATIVE_PID --base-url http://127.0.0.1:8095/v1 \
  --key-env QUALIFICATION_API_KEY \
  --record /private/long-conversation-replay.json \
  --native-log /private/native-live.log --out /private/fresh-prefix-qualification
```

The input uses the existing `agentops-exact-http-requests` format: ordered
`rows` with `request`, `request_sha256`, `task_id` and `index`.
The unchanged official harness serializes requests as canonical sorted-key JSON;
rows without the raw-body extension retain that `canonical-harness-json` mode.
Real OpenCode captures must additionally carry `request_body_utf8` (the exact
original UTF-8 body), `request_wire_sha256`, `expected_prompt_tokens` and
`expected_input_ids_sha256` (SHA-256 of little-endian uint32 token IDs).
Their `request_sha256` remains the canonical semantic digest, while the wire
digest separately binds exact bytes, whitespace and object-member order.

All raw rows are parsed without reordering, checked against their semantic and
wire digests, and rendered with the installed tokenizer before the first HTTP
inference. Original token counts **and** ID hashes must match. The bounded local
raw transport sends those admitted bytes and uses the unchanged official SSE
parser. The receipt and private per-request files preserve the actual wire mode
and digest. This is necessary because reordering nested tool-schema properties
can change rendered token IDs even when the JSON objects compare equal. A
canonicalized replay of a noncanonical capture is a distinct input variation,
not an exact replay of that original client request.

The package must include at least two append-only
tool-result continuations with at least 40000 stable rendered tokens; the first
request may be cold. Limits can be changed explicitly, and are retained in the
receipt. A short harness package cannot silently substitute for this long-context
deployment regression. Each body remains byte-identical to its admitted wire
representation; original-client provenance requires the raw-body extension.

For every request the gate uses the installed renderer/tokenizer to calculate
input IDs and LCP, captures the actual HTTP reply and joins its counters to native
metrics and the request/completed-summary log frame. It verifies:

- `prompt_tokens = prompt_read + reused` and the installed rendered token count;
- HTTP `prompt_tokens_details.cached_tokens`, `timings.cache_n`, native metrics
  `reused`, and the native summary all agree;
- a direct native prefix decision, when available, equals completed reuse;
  log/HTTP durations agree within the log's integer-millisecond rounding;
- stable append-only tool turns reuse at least the preceding prompt's last-turn
  checkpoint (including the configured trailing-effort boundary), not merely a
  token or a small shared system prefix;
- the installed process/ELF/argv identity is unchanged throughout the window.

The receipt also records checkpoint save positions/costs, input LCP and first
input divergence, native committed-tip LCP when observable, reused/read counters,
PP/decode and HTTP wall times. No arbitrary LCP is forced into a recurrent state. A live tip
may legally reuse more than the preceding *input* LCP because it includes the
previous generated suffix. Renderer/client rewrites are localized at their
first token divergence; insufficient stable tool continuations fail the gate.

The gate's `PASS` is specifically a production prefix-cache regression result.
It is not a new live task-quality, state/rollback, STOP/reset, vision, capacity or
TTCR qualification. Those gates remain separate. DFlash resets its tap sink and
drafter context for each request; warm requests feed only newly recomputed
available taps. Measure actual warm decode and quality instead of inheriting
cold-only performance. Interleaved parked conversations require their separate
memory/restore qualification before increasing the host parking budget.

Promotion and recovery automation should run this gate on the newly selected
native production configuration before recording deployment success. The
owner-approved text-first runtime has no vision or legacy MTP1207 release
requirement; archived alternate measurements do not impose those features on
the new runtime.
Keep the cache-enabled rollback identity distinct from old cold-reference pins.
The gate does not rewrite selection guards or claim that historical receipts
belong to the newly selected cache-enabled profile.

OpenCode's `max_completion_tokens` is normalized only on a deep copy passed to
an older CPU renderer witness. The precedence is the installed frontend's
`int(max_completion_tokens or max_tokens or 0)`. The original HTTP body and
package digest remain unchanged; the official harness/renderer code is untouched.
