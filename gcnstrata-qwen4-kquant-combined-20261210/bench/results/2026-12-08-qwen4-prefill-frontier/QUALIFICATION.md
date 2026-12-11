# Qwen4 PP4 qualification driver

`qualify.py` provides a native engine comparison for default-off candidate environment
arms. It records source commit, actual ELF hash, baseline config, resolved arguments
and environment, container image, exact input IDs, output IDs, and physical-owner
state observations. GPU runs belong inside the installed identity-bound lease; the
driver does not select, stop or recover production. Failure cleanup targets only a
container bearing the invocation's unique ownership label.

## Fixed actual AgentOps requests

The source is the retained `ud-loopfast-20261203` packet,
`t1-pw2-feedback-pipe-heldout-v1-raw/run/00-C0/agentops`:

- `save-retry-liveness/turn-01` through `turn-12`: public serving-code repair fixture.
- `logit-bias-cache-identity/turn-01` through `turn-07`: public logit-bias repair fixture.

No tools or commands embedded in those conversations are executed. This is native
replay of real request shapes and histories, with an explicit capped decode. It
does not establish semantic success of either AgentOps task or exercise the HTTP
server's tool orchestration.

The 19 JSON requests total 758,452 bytes. A pattern audit found no private-key
markers, service tokens, long bearer credentials, email addresses, home paths, or
non-loopback IPv4 addresses. The 25 IPv4 occurrences are all `127.0.0.1`. Raw JSON
and token IDs stay outside the repository. Token IDs can reconstruct source text;
they are private evidence as well.

The committed manifest records request identities, token identities, and rendering
provenance without raw contents. The preparation used the actual Qwen4 trunk pack's
five tokenizer files and its `chat_template.jinja`, copied read-only from amude.
It called the current `Service.encode_prompt`, including literal-marker escaping,
and the current `openai_to_messages`. Original `reasoning_effort=high` resolves to
`reasoning_effort=xhigh` in that frontend. No thinking-policy substitution was made.
All 17 consecutive pairs within the two tasks share the complete previous input
as a prefix after this rendering.

Prepared lengths are 974–21,441 tokens. The safe manifest is
`agentops-fixtures.manifest.json`; raw requests and generated bundles must not be
committed alongside it.

```bash
python3 bench/results/2026-12-08-qwen4-prefill-frontier/qualify.py prepare \
  --config "$QWEN4_CONFIG" \
  --tokenizer "$QWEN4_RUNTIME/pack-trunk40/tokenizer" \
  --request-root "$PRIVATE_AGENTOPS_ROOT" \
  --out "$PRIVATE_EVIDENCE/agentops.private.json" \
  --manifest "$PRIVATE_EVIDENCE/agentops.manifest.json"
```

Preparation is CPU-only. The rendering config and source hashes are checked again
before execution. The standard fixed-length fixture file is the output of this
directory's `probe.py --make-fixtures`; every input hash uses little-endian signed
int32 token IDs. Private per-arm `inputs.private.jsonl` captures derived continuation
inputs before GEN, and candidate derived inputs must already match the reference.

## Plan and invocation

A plan contains `arms`, with a reference first and one or more candidates. Each
arm supports `name`, `env`, numeric native-option overrides in `args`, `pipe`,
`startup_timeout`, `request_timeout`, and total `timeout`. An environment value of
JSON `null` unsets a switch, including presence-tested diagnostics. Top-level
`env`, `args`, and `pipe` are common to every arm. A bare list of arms also works.

Choose the candidate flags from a measured hypothesis; the driver does not infer
or enable optimization switches. For an A/B/B/A order, use four uniquely named
arms. Top-level `cold` defaults to `[256,2048,8192,32768,65536]`, `cap` and
`agentops_cap` to 32. An `agentops` list can select exact manifest IDs; state mode
requires both tasks for the park/remount gate. Add 131072 or 349000 to `cold` and
raise `request_timeout` when qualifying those working lengths. `READY 350000`
proves the configured capacity, not that every length below it was exercised.

```bash
python3 bench/results/2026-12-08-qwen4-prefill-frontier/qualify.py run \
  --mode state \
  --binary "$QWEN4_BINARY" --source-commit "$QWEN4_SOURCE_COMMIT" \
  --config "$QWEN4_CONFIG" \
  --model-root "$QWEN4_MODEL" --runtime-root "$QWEN4_RUNTIME" \
  --fixtures "$PRIVATE_EVIDENCE/fixtures.json" \
  --agentops "$PRIVATE_EVIDENCE/agentops.private.json" \
  --plan "$PRIVATE_EVIDENCE/state-plan.json" \
  --out "$PRIVATE_EVIDENCE/state-run"
```

`QWEN4_LAB_NAME` must come from the outer lease, or be passed using `--name`.
The default container image matches the frontier probe. No image is pulled, and
the container has no network. Model and binary mounts are read-only. The source
commit is declared by the caller and must be bound to the measured ELF by the
build/lease receipt.

Both modes explicitly use a qualification cache profile: prompt-cache 4,
prompt-cache-every 0, prompt-cache-root 0, conversation-cache 2048 MiB / 3 slots,
minimum conversation length 1 and park gain 0. The installed RAM floor is retained.
Resolved arguments are recorded; these overrides do not select a production
profile. Expert adaptation must remain disabled. Startup requires four PP stages,
350000 context, INT8 KV and all 10240 experts resident. Every request must report
zero streamed expert blobs.

`--mode clean` runs the cold and AgentOps histories without the state observer or
profiling controls. `--mode state` additionally exercises lifecycle gates and
enables state/snapshot observers. Its measurements are diagnostic and must not be
reported as clean performance. Native PP time and fresh-token counts are used for
PP throughput; overlapping GPU intervals are not added as wall time. Request wall
time and full diagnostic drain time are separate fields.

## State and lifecycle gates

For completed requests and decode cancellation, four `STATE_HASH_OWNER` /
`STATE_HASH` pairs are required: owners/devices 0–3, layers 0:10 / 10:20 / 20:30 /
30:40, total 30 GDN rows and 10 QSA layers. Exact candidate comparisons cover
output IDs, finish, input/reuse/read counts, MTP acceptance counters, and the
committed fields `L,gdn,ple,tail,pooled,kv,dead,ple_prev` on every owner.

`block_pos,residual,mtp,stale,pooled_full` remain preserved raw observations. The
legacy observer's residual is scratch, and its MTP/stale/spare-row ranges are not
an active committed-state oracle. Differences are recorded explicitly. This driver
does not assert complete physical-state or raw-MTP bitwise identity.

The lifecycle sequence checks:

- Live append reuses all consumed tokens and reads exactly one new token.
- PP4 SAVE and RESTORE each return the exact `SERR invalid 0` layer-split refusal;
  SAVE creates no file and the next request remains live.
- Switching between actual AgentOps tasks parks a conversation. Remount reuses its
  consumed prefix, emits all four successful PP4 snapshot readbacks, and verifies
  the MTP snapshot.
- Decode STOP is sent after eight received output IDs. It must cancel before the
  cap and preserve the common prefix of an uninterrupted control.
- Prefill STOP is sent at the first positive partial PP progress point. It must
  cancel before the prompt is fully read, emit no output IDs, and emit no state
  frame. In-flight pipeline work may advance the cancellation frontier.
- After each STOP, a known cold reset and fixed continuation must exactly match
  their pre-STOP controls. Cross-arm STOP states are compared only when the two
  committed frontiers match; ordinary followups always compare exactly.
- The run must contain both accepted and rejected MTP proposals.

The native protocol has no RESET command. The reset gates submit fixed inputs
with `ckpt=0`, root caching disabled, and require `RESUME=0`. The receiver drains
through both stdout `DONE` and the ordered `strata serve: prompt ...` stderr
summary before the next request. Docker can deliver those two streams in either
order; the stderr summary can even precede stdout tokens already produced by the
engine. Neither completion marker alone closes the request. All owner/state
pairs must remain before the summary within stderr, and the complete four-owner
gate still runs after both markers arrive. This prevents a late state frame from
being assigned to the wrong request without imposing a false cross-stream order.

```bash
python3 bench/results/2026-12-08-qwen4-prefill-frontier/qualify.py selftest
```

This CPU check exercises both completion-marker orders, delayed stdout tokens,
the four-owner observer and both STOP branches without Docker or GPU access.
It rejects missing DONE, missing summary, missing owner pairs, state after the
stderr summary and duplicate completion markers. Passing it is harness evidence,
not device parity.
`summary.json` records actual gate coverage, identities, metrics and raw hash
differences; `failure.json` makes an incomplete run explicit. Production promotion
and hardware qualification remain separate recorded actions.
