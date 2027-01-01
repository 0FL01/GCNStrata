# Native NemoChonk server

Run from the repository root with Python 3 and the `regex` package. By default the only
model input is the native engine's MC Fidelity Nano GGUF, including its Tekken
v15 vocabulary. No tokenizer sidecar, model download or GPU Python library is
needed.

```sh
python3 -m serve.nemo --model /path/model.gguf --engine /path/strata-nemo --ctx 8192 --port 8080
```

Defaults to `127.0.0.1`. Set `STRATA_API_KEY` in the service environment to
require `Authorization: Bearer …` or `X-Api-Key` (comma-separated keys are
accepted). Prefer the environment over `--api-key` to avoid exposing a key in
process listings. Non-loopback binding requires a key; use a TLS proxy for
network traffic. `/health` is public and indicates subprocess liveness, not
inference success. The adapter never logs request or response bodies, headers, raw native stderr
or error details. See [progress](#operator-progress) for operational events.

For weight verification install the system `b3sum` package in the serving environment.
For the pinned amude image, staging includes a verified copy of the host package
under `/src/serve/nemo/b3sum` for independent starts. On Linux the guard can supply a fresh read-lease proof at guarded startup
through `/src/configs/.weight-proof.sock` on the read-only configs bind. This socket
only returns pinned digests and file identities, never accepts control commands.
Missing proof requires a full multicore BLAKE3 check of the open file. An invalid
proof or failed check aborts startup. Existing model IDs on the wire and the KV
namespace stay unchanged. Old adapters do not use this optimization.

For production, run `python3 -m serve.nemo --config /configs/nemo.json` with
one `STRATA_API_KEY` supplied by the service environment. No CLI overrides,
duplicate or extra fields are allowed. D10 builds the D9 production graph and
its 8192-token chunks / 256-token microbatches into the native engine. Use the
binary and adapter from the same revision; a D9 binary still depends on the old
switches. Roll back the pair, not just the executable.

Baseline `--config` sets `NEMO_MTP=1` and `NEMO_LOCK_EMBED=1` as execution policy.
Only those exact `NEMO_*` settings may already be present. Even old switches
with matching values fail startup. Allow sufficient memlock for the 816 MiB
host embedding table. The adapter requests sample counters privately via
`NEMO_DRAFT_STATS=1`. The D9 RAM budget is a separate optional JSON integer
`ram_cache_mib` (0–49152 MiB, omitted or zero disables RAM, not GPU reuse).
A positive budget sets `NEMO_RAM_MIB` internally; never export it for `--config`.
The optional production JSON field `profile` is `"off"` by default. `"t1"`,
`"t2"` and `"t2-think"` require a matching D12 engine and an absolute
`steering` file path; omit `steering` when off. Keep both inputs immutable.
Before launch the adapter checks SHA-256 of the steering file and the entire
H5 GGUF against the pins in `engine.py` (allow an extra model read at startup).
Only the child receives `NEMO_PROFILE` and `NEMO_STEER`; never export them.
For standalone use, add `--profile t1` (or `t2` / `t2-think`) and
`--steering /absolute/path/edge0.f32` instead of `--config`. The adapter
requires a matching native profile acknowledgment; an old D10 binary is not
an opt-in implementation. The profile is fixed for the process. Standalone health and the `engine` object in `/metrics`
report the profile and, when active, both hashes. Only `t2-think` changes the
sampler at reasoning boundaries (`Y 0.5` inside, `Y -1` outside); `y_draws`
and `y_changes` in timings and latest request metrics count enabled draws
and explicit sampler changes, not implicit prompt resets.

The optional JSON string `decode_plan` defaults to `"stock"` (legacy behavior).
The only [qualified MI50 deployment](../../docs/OPERATIONS.md#current-production)
is `"decode_plan": "mi50"` with `"profile": "off"` on H5, 32768 MiB RAM,
500000 context and four gfx906 cards. Steering configurations remain research
options, not part of this qualification. The MI50 plan requires an explicit
`profile` in production JSON, even when off. For standalone
runs use `--decode-plan mi50`. The plan is process-wide and independent of
`profile`. Never export `NEMO_DECODE_PLAN`: only the child receives it for
`mi50`. Startup in this revision requires `READY mi50 h5mx1` or
`READY <profile> mi50 h5mx1`. Never mix an older MI50 adapter and this ELF.
`/health` and the `engine` object in `/metrics` report `"decode_plan": "mi50"`
and `"weight_layout": "h5mx1"`. The stock plan retains the previous layout.

H5MX1 is a lossless device representation, **not** a new GGUF. Only the
MI50 plan uses it. At load time each MXFP4 bank is split into unchanged
16-byte payloads and E8M0 scales. Up packs a positive row minimum and 24
2-bit offsets into 8 bytes. Down packs four 64-lane mask pairs per 256 blocks
(base 119, MTP 120); outliers and marker collisions use a 256-byte escape.
All payloads and reconstructed scale bits are checked before serving. The
adapter requires the original pinned H5. No offline converter, sidecar or
writable model mapping is needed. GPU 0 gathers target embedding rows from
the same read-only host mapping as MTP into its own pinned tile; production
still requires `NEMO_LOCK_EMBED=1`. All expert banks stay resident on GPU.

The MI50 plan overlaps the sparse DSA index path with K/V/Q projection
on the existing MoE fork and stages per-head GDP inputs in shared memory.
For unfiltered unit-temperature draws a split-head DMA reduction may certify
the original CDF choice; uncertified draws reuse the same scores and seed.
Check `local step=… front=…` and `unit direct=… fallback=…` at orderly
`NEMO_CHAIN_TIMES=1` lab teardown for actual exposure. These counters include
warmup/discarded kernel work or sampler attempts, not user-visible tokens.
Changing the plan requires a process restart, not an in-session toggle.

For diagnostic runs use explicit `--engine` and `--model` instead.

Example stock JSON, **not** the MI50 plan. The matching
[MI50 template](https://huggingface.co/MECHUK/NemoChonk-Nano-95B-A7B-Heretic-MC-GGUF/tree/ee438d1bf0be277be08d2c920dcf6c5fb1811798/d13) explicitly sets `"profile": "off"` and
`"decode_plan": "mi50"`; both examples omit Vision. The MAX reasoning
setting belongs to requests, not this file.

```json
{
  "arch": "nemo",
  "exe": "/qualified-strata",
  "model_name": "mistral-5-nano",
  "model": "/home/radneon/models-nvme/nemo.gguf",
  "context": 500000,
  "ram_cache_mib": 32768,
  "bind": "0.0.0.0",
  "port": 8080
}
```

For OpenCode set `limit.context` to `500000` after deployment. This includes both input and generation; reserve output space when constructing prompts. Use the matching engine, adapter and a new profile JSON together; do not edit the previous release profile.

- Public `GET /health` reports `status`, `loaded`, `model`, `max_context`,
  `api_key` (boolean only) and `images` (whether Pixtral is enabled). It returns 503 during shutdown
  or after engine exit. Authenticated `GET /v1/status` adds `activity.in_flight`
  (preparing, queued and running jobs). Pause clients before maintenance; this is not a drain.
- `GET /v1/models` reports `mistral-5-nano` (override via `--model-id`).
- `POST /v1/chat/completions` accepts JSON with a Content-Length, up to 16 MiB.
  Supports text, `tools` (`auto` or `none`), tool history, `reasoning_effort`
  (`low`, `high` default, `max`), `temperature`, `top_p`, `top_k`, `min_p` (0–1, default 0.005), `seed`,
  `stop`, `max_tokens` or `max_completion_tokens`, and `stream`. Omitting the token limit
  permits the entire remaining context; a larger limit is clipped. Use
  `reasoning_effort`, not Qwen thinking switches. Only neutral penalties
  (repetition 1, frequency and presence 0) are supported.
  Nonzero `min_p` requires an engine
  supporting the optional fifth sampling argument. Tools are
  advertised in the prompt, not executed or schema-constrained by the server.
  `parallel_tool_calls: false` ends output before a second tool call. Function
  `strict: true` is rejected; an unadvertised generated name is an error (502), not a valid call.
  Without tools or with `tool_choice: "none"`, a native tool marker ends output
  without emitting a call. Stops apply within content, reasoning, function names
  and arguments. Only act on `finish_reason: "tool_calls"` after validating the
  calls: `stop` or `length` can leave partial arguments. History preserves
  string arguments byte-for-byte, including empty strings, rather than
  reserializing JSON as the Python mistral-common tokenizer does. Returned
  tool IDs are nine alphanumeric characters; incoming IDs remain opaque.
- Streaming sends SSE chat chunks, optional `stream_options.include_usage`,
  and `[DONE]`. Cancellation returns 409 before streaming starts. Once SSE
  has started, failures (including cancellation) can send an error object
  followed by `[DONE]`; the sentinel alone does not establish success.
  SSE keep-alive comments cover queueing, prefill and decode. Both `reasoning_content` and `reasoning` carry the same text;
  use **one**. Aggregate function arguments by tool index. Send back assistant
  messages and matching `tool_call_id` results on continuation. Assistant history
  accepts `tool_calls: null` and `thinking` parts with `closed: false` (omit
  `[/THINK]` but retain the assistant end-of-turn token by default).
  To continue a final assistant text or thinking prefix, set
  `continue_final_message: true` (or `prefix: true` on that message) without
  `add_generation_prompt: true`. This omits EOS; an open thinking prefix
  routes new tokens to reasoning until `[/THINK]` or `[TOOL_CALLS]`.
  As in the [official parser](https://github.com/mistral/Mistral5-NemoChonk-Preview/blob/16916ca8d880553d3fa46e40715654c1b6d2f2c3/vllm/parser/mistral.py),
  a tool name followed directly by `{` also starts arguments.
- To cancel reliably, POST `{"id":"chatcmpl-…"}` to `/v1/cancel` using
  the stream's `X-Request-Id` / chunk ID. Queued requests can also be cancelled.
  Resets and failed writes cancel work. A TCP FIN alone can be a valid
  half-close; streaming probes it with an SSE comment, but a non-streaming
  client that closes gracefully may still run to completion.
  Cancellation is checked between decode steps and at each native `MORE`
  prefill boundary (not a wall-clock deadline). The adapter
  sends `C` to continue or `X` and drains `OK 0` before releasing a cancelled
  session.
- `GET /metrics` returns AgentOps-compatible activity and latest successful
  token counts. Response `timings` include IPC and any
  namespace, image and RAM work during prefill, not just device execution. `usage.prompt_tokens_details.cached_tokens`
  reports the backend's reused count.

## Private session protocol

One lock covers the full request, including image encoding. For RAM or multiple
credentials, `N` selects a random process-local 32-byte namespace on first use
and each credential change. No key is sent to native. A change drops the token
mirror, visual binding and Python embedding LRU. `V` then binds images if needed.

`P` sends all rendered IDs. Within an unchanged binding, `K` can send just the
suffix after at least 4096 mirrored IDs; native checks CRC32 and Adler32 and
`STALE` retries once with `P`. `MORE` requires `C` or a drained `X`. Only after
`OK reused` (and `M` with RAM enabled) does the adapter install the new mirror.
`S` appends every returned token, even if a stop or cancellation prevents HTTP
output. No command is abandoned mid-reply. After cancellation during prefill,
the next full `P` can still reuse the committed native prefix.

With RAM enabled, `M` reports the installed prefix and computed suffix plus
cache counters. An allocation failure counter is not an inference error. A
malformed or inconsistent report fails the request before sampling, without
publishing a mirror. A failed binding or cancellation acknowledgement closes
the engine rather than risking reuse in an unknown state.

## Operator progress

`--config` enables request logs on stderr. On amude use `./stratactl logs --follow`
or `./logs.sh --follow` from `~/strata`. For standalone `--model ... --engine ...`
add `--log-progress` explicitly. Drain stderr when capturing it in a subprocess.
A bounded background writer drops events if the sink stalls (256 queued
lines); inference and cancellation never wait for the operator.

- `[REQ] #N` is an admitted chat, with a process-local number (not an API ID).
  `pending` counts other admitted jobs, including any running one. `[START]`
  marks slot acquisition; `queue_s` excludes body parsing and tokenization.
- `[VISION]` reports image count, projected rows, embedding hits and encoding
  time on requests with images. A hit is not a token-cache hit.
- `[PP] pos=X/Y` is the committed cursor at a native chunk boundary, **not**
  fresh work. `chunk_tps` uses consecutive cursors. The engine first reports
  exact reuse on completion: `[CACHE] mode=cold|continue|restore|ram` and final
  `[PP] pp_tps` (fresh input only, zero for full reuse). `restore` means a
  saved ancestor rather than continuation at the previous cursor. `ram` marks
  a RAM donor. With RAM enabled the same bounded `[CACHE]` event includes
  `nemo_ram` counters (times in microseconds, resident cache bytes, evictions,
  expiry, pressure and allocation failures).
- `[THINK]` and `[DECODE]` mark the current phase, first seen and then every
  128 draws or 2 seconds at a draw boundary. `tg_tps` is cumulative target
  draws divided by synchronous sampling time across both phases, **not**
  accepted drafts added to output. `mtp` is accepted/offered. `reasoning`
  counts the reasoning payload, excluding control markers.
- `[DONE]`, `[CANCEL]` or `[ERROR]` terminates the record. `ttft_s` measures
  handler entry to first native sample (not first visible text); zero if none.
  For SSE, `first_delta_s` is time to the first successful payload delta
  write (excluding role and heartbeat). `total_s` includes queueing and
  response writes up to the event. Access
  probes and requests rejected before admission are not logged.
- Authenticated `GET /metrics` adds `live.progress` while a slot is occupied,
  refreshed at chunk and phase boundaries and every 16 generated tokens.
  `requests` still describes the last completed inference, not live work.

## Native Swarm (D20)

D21 Overdrive uses the `SWARM 3 FLOW` handshake. Install the matching
server and native binary together. No experiment variables are required.

The standalone 500000-token MI50 service with Lite, Engram `content-v3`,
MTP and 32768 MiB RAM cache probes native support before listening.
`GET /props` reports three slots, **each** with a 500000-token context
including output. This is automatic admission of independent requests, not
a request to launch subagents. A single client keeps the Zenith pipeline.

* Text at `(temperature, top_p, top_k, min_p) = (1, 1, 0, .005)` can
  share the four GPUs across three simultaneous sequences. The four stages
  execute successive **independent** rows concurrently. The owner fences
  membership changes. During a long prefill, decode may resume between
  pipeline diagonals; on cold admission two comparable new prompts can
  share a FIFO after the first prompt. More clients can wait in the queue.
  When competition ends, the survivor resumes speculative decoding in C1.
* During shared decode the target samples exactly once per authorized draw.
  No client supplies another's seed or receives a rejected provisional ID.
  The adapter grants up to 128 draws but must acknowledge each one. With two
  active text streams and eligible windows (16–128 draws per lane ending at
  or below 98304 positions), Duo can attempt MTP through stage 2. Flow lets
  one lane pass a repair in the other, checking its ordinal and seed before
  waking a client. Other windows use ordered draws. Auxiliary shifted rows
  remain host-backed; only adjacent eligible windows reuse a scratch mirror.
  Shared steps do not report C1 acceptance; `draft_n=0` is legitimate.
* The third history uses the edge replicas for full vocabulary projection.
  The interior head banks can still be lent to long prompts. When parking,
  the coordinator reuses pinned prefill stripes and populates private RAM
  pages only after admission. The retained lane can resume from a checkpoint
  without depending on speculative proposals made for any other session.
* Vision and other sampling settings, including explicit `min_p=0` with
  forecast, are exclusive. They take the next free engine after active
  streams drain. Cancellation is cooperative; no other stream is reset.
* On authenticated `/metrics`, `live.lanes` tracks running requests. Totals
  `swarm_epochs`, `swarm_joint_rounds` and `swarm_peak_width` count entries,
  native draw rounds completed with at least two participants, and maximum
  native draw width, respectively. They are **not** HTTP arrival counts or
  throughput. Engram counters are process-wide; only isolated requests
  publish a per-request delta. Use end-to-end time to assess actual work:
  delegating a task can increase total generation enough to lose to Solo.

## Admission and recovery

The server accepts up to 32 simultaneous connections (excess connections are
closed with a best-effort 503). Up to three chat requests (two on the serial service) can read, parse and
tokenize bodies concurrently. At most eight chat requests total can prepare,
queue or run; excess chat requests get 429. Status and cancellation bypass
both chat limits, not the connection cap. Use an upstream proxy with request
and connection limits. Cancellation JSON is limited to 4 KiB.

The native process has 600 seconds to send READY and 300 seconds per command
(including writes and partial replies), not per whole completion. A timeout
kills the engine. Unexpected engine exit fails the standalone server so an
external supervisor can restart it; there is no internal restart loop. SIGTERM
stops admission, interrupts incomplete reads and allows two seconds for active
inference to yield before killing a stuck engine. Intentional shutdown exits
successfully. Use a supervisor policy that restarts on failure only.

CPU-only tests (generated metadata, mock process and real loopback HTTP):

```sh
python3 -B -m unittest discover -s tests -p 'test_nemo*.py'
```

## Optional resident Pixtral vision

Use a separate Python 3.11+ environment. The CPU path tested on amude uses
`numpy==2.5.5 pillow==13.0.0 opencv-python-headless==5.1.0.95 mistral-common==1.13.1 regex`.
No Torch dependency for serving. Set `OPENBLAS_NUM_THREADS=14` before starting
on the 16-core host. Allow about 3.2 GiB resident host weights plus scratch;
CPU-only mode never allocates GPU memory. Large images can take tens of seconds
or more. The text-only configuration does not import these dependencies.

```sh
python3 tools/nemo_oracle/import_vision.py /models/nemochonk-vision-8b1fcd46
```

This selects 276 BF16 tensors (3,339,231,232 payload bytes) from shard 3 of
`mistralai/NemoChonk-Nano-95B-A7B-Preview` at `8b1fcd46eae2d962c3ccdab0d1dc929990ac2a07`.
Expected `vision.safetensors` SHA-256, checked on load:
`5eb0a9dbca72dbd8364ab90de951b0520884a5f26895bf6b3e005c5e605eddd1`.
Pass `--vision /models/nemochonk-vision-8b1fcd46/vision.safetensors` or set the
optional production JSON `vision` field to the absolute read-only mount path.
The original MC Fidelity GGUF is still required. Use the matching engine with V support.

In the OpenCode OpenAI-compatible provider, set the model entry under
`provider.<provider>.models.mistral-5-nano` to include
`"attachment": true, "modalities": {"input":["text","image"],"output":["text"]}`.
Verify `/v1/models` lists `image` in `modalities.input`. User `content` arrays
accept `{"type":"image_url","image_url":{"url":"data:image/png;base64,..."}}`
interleaved with `{"type":"text","text":"..."}`. PNG/JPEG/WebP only, no network
or file URLs, static images up to 16 MP, 16 images and 16,384 projected rows per
request, within the 16 MiB request cap. The grid rounds up to 28-pixel cells after
scaling the longest edge to at most 1540. Prompt usage includes all visual markers;
`prompt_tokens_details.image_tokens` counts embedding rows only. For SSE use
`stream_options.include_usage` for final `timings.vision_ms` (encode misses only)
and `vision_cache_hits` (includes a retained native binding).

A 64 MiB embedding LRU is keyed by source bytes, weights and preprocessing profile.
The adapter also compares the ordered grid positions and digests before each P/K.
A changed binding sends V (including V 0 on return to text). It drops proposals
and caps active reuse at the first added, removed, moved or byte-different
projected row. P still checks the token prefix. An appended image can therefore
keep an entire text turn or earlier images; replacing an image with identical
placeholder IDs cannot reuse state past a changed embedding. Reuse requires a
committed tip or surviving checkpoint. No visual branch enters the text RAM
donor pool. N still resets the active prefix unconditionally.

### Streamed GPU tower and engine protocol

Build the optional adapter library on the gfx906 host (with ROCm rocBLAS and
its gfx906 Tensile library installed):

```sh
/opt/rocm/bin/hipcc --offload-arch=gfx906 -O3 -shared -fPIC src/nemo/pixtral.hip -lrocblas -o pixtral.so
```

Set `--vision-gpu /absolute/path/pixtral.so` in addition to `--vision`, or
`"vision_gpu":"/absolute/path/pixtral.so"` alongside `vision` in the operator
JSON. Treat the library as executable code: only mount a trusted, qualified
build read-only. This is not a request option. The adapter needs GPU access in
the same device order as the engine. Without this option it remains CPU-only.
On an embedding miss, <16 projected rows use CPU. Otherwise, inside the engine
session lock, GPU 3 processes all 30 blocks using FP32 rocBLAS, BF16 weights
streamed through two pinned host buffers, and 128-query attention tiles. CPU
handles patches and projection. If the pool plus 256 MiB headroom cannot fit
after BLAS startup, it falls back to CPU before changing the input. The pool
is released on return (also on cancel), not the HIP process context or loaded
kernels. A max-grid encode needs about 1.33 GiB transient plus runtime overhead.

Private engine pipe: `V count\n` followed immediately by `count` binary records
(no final newline). Each is one signed little-endian int32 absolute zero-based
prompt position followed by 3072 little-endian FP32 elements. Positions must be
unique, non-BOS, inside context, and correspond to token 10 on the next P/K.
Maximum count 16384. `OK count\n` acknowledges atomic replacement and safe
rewind, not a reuse count. Malformed binary framing terminates the child. `V 0\n` clears all rows.
The adapter owns digest identity; it never sends K across a binding change.
Unchanged bindings persist through P/K, C/X, snapshot recovery and decoding;
R clears the token state, not the binding. Existing text-only clients need no V.

### Engram L1 V3

This is a fixed optional H5MX1 graph, not a new steering profile. Only `profile=off`, `decode_plan=mi50`, `ram_cache_mib=32768` with the qualified `engram` bundle directory and explicit `engram_scope=content-v3` enable it. Omit the field for ordered OFF Fix. Do not select by environment variable. The release guard pins the read-only bundle including the 104,449,681,792-byte Q8_0 table. The service checks its inventory and requires native confirmation; read failures invalidate the engine. `engram_sha256` on health/status identifies the manifest. For isolated requests authenticated `/metrics` reports Engram evaluations (including drafts evaluated by the target), gates fired and host reads/bytes/cache hits, not committed-token counts or physical media traffic.

Use the [native V3 adapter](https://huggingface.co/nxtlvltech/NemoChonk-Nano-95B-A7B-Engram-L1-Graft-V3/tree/7cbec9ba54ddc54c12af7ac3a37396f0bf348a85), not Basalt. Logical layer 1 starts after MC blocks 0 and 1. Normal Tekken bytes advance a causal 256-byte UTF-8 suffix; controls including image delimiters clear it and receive no graft. Query the pinned DS4.1 tokenizer without added controls and hash 2/3/4-grams into 24 absolute rows. A private suffix follows each speculative path. Rewinds derive the suffix from the exact committed prefix; file snapshots are disabled for this graph. The key and value weights are scaled by exact powers of two for FP16 storage; one tiny key term is restored separately in FP32. Inputs and projection results round to BF16 precision. Only stream 2 receives `gamma * g * v` when the sigmoid `g >= 0.705` (no threshold subtraction). Values are projected only for selected rows.

The `content-v3` experiment applies retrieval to user text, tool results, raw documents and visible answers, but not system instructions, tool schemas, model settings, THINK or tool-call syntax and arguments. It changes which positions are valid, **not** the V3 projection or threshold. Inside a thought the model still runs its normal unlimited-by-the-graft forward pass; the donor sees no bytes and zero rows. The tool-call boundary stays masked through arguments. User and result controls open clean suffixes. `masked` counts zero-row positions including controls; `evaluations` counts target positions considered, including masked positions skipped before projection. The native handshake, health, digest and RAM namespace identify the scope. This differs from the original all-text trial.

### D15 Lite and sampling defaults

A [Lite build](../../docs/INSTALL.md#compiled-hyperloop-lite-d15-single-pass-candidate) requires Engram `content-v3`. `profile=off` disables steering, **not** Lite. Check `hyperloop=lite`, `bridge_sha256` and `predictor_sha256` in addition to the Engram manifest. These pins also separate the RAM cache namespace. The one-pass tail has no second KV or recurrent history.

All Nemo profiles default to `temperature=1`, `top_p=1`, `top_k=0`, `min_p=0.005`,
including direct `Engine.sample` when the cutoff is omitted. `/props` exposes the
HTTP defaults and `/metrics` records the effective sampler on completed requests.
For historical unit comparisons explicitly pass `min_p=0`. The private pipe
sends the cutoff on every `S` call, including zero; the old four-field `S` is a
legacy unfiltered operation, not a way to request the server default.

The filtered path samples in descending logit order. `min_p=0` at unit temperature with `top_p=1, top_k=0` uses token-ID order, so the same seed does not isolate filtering alone. MTP remains active in both cases.

### D14 speculative execution

Deploy the matching adapter and engine together. With `content-v3` and the unfiltered unit sampler (`temperature=top_p=1`, `top_k=min_p=0`), the adapter sends `H current next following` internally. All three are successive 63-bit seeds from the request RNG. Only `current` samples the target. An accepted draft does not advance that RNG an extra step. Other settings keep `S`; an S-only native throughput test misses this optimization. No client, HTTP or config change is needed.

The native drafter can also propose one token from a matching suffix of numbered source in the prompt or a tool result. It never writes a target token or a cache entry based on that guess. Rewinds invalidate the index unless its entire indexed prefix is unchanged. Masked restarts can borrow stage-zero streams; concurrent Engram reads cannot. Same-seed comparisons across versions should check output IDs and committed target/draft state. Proposal counts and speculative read counters can change. Within the same version and sampler, also check proposal verdicts after cancellation and RAM restore.

### D23 working-memory draws

The standalone handshake `SWARM 3 FLOW M31` advertises the embedded action readouts. They are **not** a new API field, prompt, context extension, hidden draft loop or tool executor. D22 clients require no changes. The model sees the same V15 input. Sampling can change for MAX text requests with stock OCM guidance, shell schema, a meter and/or notes, default 1/1/0/.005, no stop strings and at least 256 available positions. [Eligibility](memory23.py) is conservative, not a permission check. Restrictions in natural language cannot reliably enforce a tool policy. Only grant tools the caller may actually use. As with other actions the client owns execution, validation, confirmation and isolation.

- At prompt end the learned router considers pressure, H5's committed tip and metadata. Above the training capacity only the pressure feature saturates. For write, require an older single-shell result over 8192 bytes and four newer tool groups. The learned receipt procedure targets older large shell groups and leaves source references; it is **not** a general free-form summary. No guaranteed trigger or guaranteed avoidance of compaction.
- With notes, an early recall vote must also survive the natural end-of-thought check. No assisted second search after an archive action in that task. Normal unassisted tools remain available. Stop correcting at the free search field, unrelated action/content, completion or 256 assisted draws. No shortened overall response budget.
- `M23 lane flags` reads a tip without returning features. Early bits: notes and linked numeric evidence. `4` asks for the late vote. `B23 head seed` samples from temporary full host scores and commits the sampled ID. `WM23` is a one-row WS round: each active slot sends `1 head seed`, inactive `0`; head 0 ordinary, 1 write, 2 recall. Drain the previous ACK window before a vote or assisted draw. The correction does not change checkpoint logits, KV, GDP or MTP directly. The resulting IDs do change subsequent state. Keep graph and server versions together; never transfer snapshots between releases.

#### D25 RC4 on the D24 striped index

The handshake and API are unchanged. Use the paired [build inputs](../../docs/INSTALL.md#compiled-working-memory-d25-rc4). Only the writer residual was recalibrated; recall and both decision heads retain their previous weights.

1. Evaluate the user text **after** a leading OCM meter as well. A request to summarize without tools can share that message. Neither head assists such a request. Recognize follow-up note markers only after the first marker. RC3 also checks explicit no-tools phrases when compaction is appended to the latest note itself. There is no separate delimiter: a quotation in that note can conservatively suppress assistance for this step. This is not a permissions mechanism.
2. A selected write may be premature. With a parsed previous input `P`, client limit `C`, and actual committed prompt length `N`, RC2 skips the correction when `N + 128000 + min(64000, 4*max(0,N-P)) < min(C,430000)`. Otherwise the same learned selection still applies. Unknown budget keeps the earlier behavior. This is a veto, not a threshold that writes memory. The base model can always choose actions on its own.
3. A recognizable standalone projection resets the old pressure but is not a search. Defer assisted recall past the first projected prompt: at that point the draft may be visible before the client publishes the excluded blocks. A spacer is not a new tool step. After an intervening action or a new user request, a learned lookup may be selected again. An earlier search in the same task still suppresses assisted retries.
4. RC4 also defers a selected write while older notes exist and four large single-shell results are still arriving back to back in this user task. On the observed 430K Solo profile only, require four increasing previous input meters and a further increase at prompt install. With peak increase `G` over these four steps, defer if `N + 64000 + 2*G < 402000`. A small output or a new user request ends that run. 402000 is a measured client compaction boundary on ASCII fixtures, **not** a safe context size. A change in output density, parallel results or a long response can still trigger compaction or exhaust the 500K context. The veto never limits generation or authorizes a write by itself.

After automatic compaction the client may append a note to the end of a checkpoint. RC4 does not treat an embedded marker as a leading note; recovery can then depend on unassisted tool use. These are request-local observations, not access to a client's files. The engine cannot confirm publication, execute a lookup, guarantee lossless recall, or stop an unassisted repeat. A word matching a numeric field can be unrelated to the requested fact. Count actual delivery, stale values and unnecessary searches, not just votes or `WM23` frames. [D25 evidence](../../docs/goals/ledger.md#h-nemo-d25-memory).
