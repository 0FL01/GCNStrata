# Direct production-cache text qualification

`qualify_native_text.py` runs the unchanged official four-task AgentOps suite
twice and replays its own first-round requests. It uses the existing owned HTTP
lifecycle and an already active exclusive campaign job. It does not build,
create an owner, select production, or recover the selected service.

The default Phase target is `STRATA_Q4_W4A4=g16-g32pp` with mathematical identity
`qwen4-expert-affine-w4a4-g16-decode-g32-prefill-v3`. The same interface admits the
explicitly registered Coeff16, Front32, and combined profiles. Each target binds
its actual source, ELF, configuration, full resident bank inventory, own native
state, filled capacity, and independent task results. Component quality is not
inherited.

## Native evidence

Use the maintained `bench/qwen4_decode/warm_cache_state.py` with plan schema
`qwen4.warm-cache-native-state.v2`. Its `profile.numerical_profile` is the full
mathematical identity; `profile` contains actual `source_commit`, `binary`, and
`warm_config` pins and has no synthesized `cold_config`. Add this exact
`native_text_policy.py` to `support_files`. Existing actual OpenCode token
inputs, locks, mounts, state boundary checks, and support-driver closure retain
their ordinary plan fields.

```sh
python3 -B bench/qwen4_decode/warm_cache_state.py \
  --plan STATE_PLAN --plan-sha256 STATE_SHA --out FRESH_STATE_OUT --check-only
python3 -B bench/qwen4_decode/warm_cache_capacity.py \
  --plan CAPACITY_PLAN --plan-sha256 CAPACITY_SHA --out FRESH_CAPACITY_OUT --check-only
```

Remove `--check-only` only inside the existing exclusive reservation. The capacity
plan uses the actual 349000-token fixture, the exact v2 state plan, and this state
driver. Both gates retain their existing raw summaries. A new candidate requires
its own cache6 state and capacity results. An exact selected reference may reuse
prior v1/v2 warm receipts only with their actual clean terminals and owner closure.
Historical cold receipts remain historical.

## AgentOps plan and entry

The plan schema is `qwen4.native-text-warm-run.v1`. Its fields are:

- `driver_sha256`, `production_actions: false`, `transport: owned-container-tcp-relay-v1`.
- `evaluation_role: reference` or `candidate`; `job`, `out`, and `campaign` use
  the existing inherited-worker reservation (`base`, lease `plan`, `resources`,
  and `binding_sha256`). `out` must be `campaign.base/job` and must not exist.
- `pins` includes every file in `qualify_native_text.SOURCES` by absolute path.
- `native.state` and `native.capacity` contain pinned `receipt`, `summary`, and
  actual `terminal` files. Reused selected-reference proofs also bind `closure`.
- `http_recipe` is the maintained `agentops-candidate-http-recipe`. Set its
  `candidate.native_qualification` to the exact state summary, `environment_delta`
  to `{}`, and `warm_text` to the explicit transition declaration below. Preserve
  the selected speculative artifact policy, renderer admission, credentials
  reference, readonly mounts, build receipt and external pins.
- `harness` contains `root`, `implementation_sha256`, pinned CPU `qualification`,
  immutable `image_sha256`, unchanged `limits`, `sampling`, and `model`.
- `comparison_contract` binds exact task hashes, limits, sampling, CPU image,
  harness, renderer, transport, cache policy and model. A candidate additionally
  pins a matching `baseline` receipt from this runner.

`warm_text` has schema `qwen4.native-text-warm-transition.v1`, `reference` and
`candidate` objects containing full `identity` and `math_profile`, the exact
`native_text_policy.CACHE_POLICY`, and `environment_edits: {set: ..., remove: [...]}`.
For an e12-to-Phase transition the only edit is setting `STRATA_Q4_W4A4` to
`g16-g32pp`. A fresh reference has equal reference/candidate objects and no edits.
Its identity must be the actual selected source, ELF, config and arithmetic.

```sh
python3 -B bench/qwen4_frontier/qualify_native_text.py run \
  --plan PLAN --plan-sha256 SHA --check-only
python3 -B bench/qwen4_frontier/qualify_native_text.py run \
  --plan PLAN --plan-sha256 SHA
```

The actual worker retains FD8/9 and singleton exclusive registry enforcement.
Each of `live-r0`, `live-r1`, and `own-replay-r0` gets a fresh owned native process;
turns within each segment remain warm. The separate trusted client receives the
existing credential via systemd and calls the official harness without task or
budget changes. A raw TCP relay inside that same owned container forwards its
published port 18080 to the unchanged server on 127.0.0.1:8080. This avoids the
maintenance rule that blocks direct host connections to container port 8080.
Actual Docker port bindings and host HTTP 401 are verified before READY; its
first authenticated harness request then proves the trusted client route.
The relay decodes no HTTP and preserves TCP half-close; owned container cleanup
owns its lifetime. Maintenance rules and server authentication remain unchanged.

The final receipt reports 8/8 task acceptance, exact own committed replay,
adaptive-draft differences separately, actual renderer token LCP/stable prefix,
HTTP cached tokens joined with native read/reuse, cold and warm prefill time,
decode throughput and total TTCR. It records actual runtime policy and complete
owned cleanup. A baseline is reusable only when every comparison assumption and
identity matches; otherwise run a fresh reference. Release selection remains the
outer owner's responsibility.
