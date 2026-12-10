# Explicit GDN R2/commit64 runtime successor

R14 isolated complete-GDN measurements support replacing the three local Q8
projections with their existing R2 implementation and bounding the commit
recurrence to its actual 64-thread CTA. The retained 4c340639 device arithmetic
and component ablations are the source of this successor. The source change
does not itself establish a full-layer or full-model speedup.

`Qwen4HeadEp4Options::gdn_profile` is immutable after construction. It defaults
to `Legacy`. The only new value, `Rows2Commit64`, selects the measured combined
entry points for widths 1 through 8. This includes a final narrow prompt chunk;
widths above 8 keep the original MMQ producer and original bulk commit. The
runtime's expert phase distinction remains verifier G16 and prompt G32.

The numerical target is
`qwen4-head-ep4-gdn4-r2-commit64-qsa2-phase-experts-original-dense-head-v1`.
Owner witnesses, native INFO/DONE and the session configuration fingerprint use
that identity. Legacy retains its exact previous identity. Session layout and
file format are unchanged, but a session from one numerical target is refused
by the other's configuration check before device mutation.

The standalone native adapter accepts:

```text
--gdn-profile legacy
--gdn-profile rows2-commit64
```

There is no process environment selector or live profile mutation. The ordinary
production executable does not dispatch this standalone runtime. Original dense
weights, original head, experts, canonical state layout, per-layer retained
pending arenas, accepted taps, cancellation, abort and all-layer commit admission
retain their existing implementation. The profile adds no device allocations.
The rejected experimental bulk DMA path is explicitly disabled by every new
cost-harness layer and is not selected by the runtime.

## Bounded hardware discriminators

The existing full40 functional probe adds `--check-r2` and `--plan-r2`; old
`--check` and `--plan` retain Legacy. Its full original-head T1/verifier test,
all 18 accepted-prefix cases, A/B/A keep0, submitted-graph cancellation,
late rank2/layer35 rejected producer, abort and bulk RESET replay remain intact.
The new profile must pass these checks before its runtime cost result is admitted.

`qwen4_head_ep4_gdn_layer_cost_probe` constructs Legacy EP4, the R2 successor and
the selected e12 whole-layer control in one executable. Inputs are actual
layer0 token embeddings and original layer0 weights. Each arm reconstructs its
own declared prefix; no cross-profile token/tensor equality is required. Every
narrow keep, full output/route/state, graph A/B/A and immutable-weight guard is
checked. The unchanged width512 EP4 path additionally requires exact Legacy
versus successor output, routes and state.

Two independent clean ABBA comparisons measure the successor against Legacy
EP4 and against the selected implementation. Body GPU time, body-plus-commit
GPU span and complete host time remain separate. No diagnostic event nodes
enter either pair. Route counts expose the actual skew for every arm. The
selected bulk implementation includes its real mapped route readback, CPU
grouping, shared overlap and production buckets. This is a layer0 comparison,
not an inference from an unrelated layer or GU-only kernel.

```text
qwen4_head_ep4_gdn_layer_cost_probe PACK GGUF_CSV IDS_TEXT PREFIX WIDTHS_CSV ABBA_CYCLES
```

`qwen4_head_ep4_runtime_cost_probe` measures complete40 verifier GPU time and
the verifier-plus-accepted-commit host envelope for T1/T2/T3/T8. Full40 weight
sets cannot coexist within the supported reserve, so the experiment uses four
sequential, independently loaded blocks: Legacy, successor, successor, Legacy.
Only one runtime allocation set is live at a time. Model loading, capture,
warmups and prefix RESET/reconstruction are outside the timed samples. Each
sample commits all supplied rows; own picks, the last full original-head row,
all40 state and the accepted frontier must replay exactly. The accepted-tap
pointer and row extent are checked; this probe does not compare tap values.

```text
qwen4_head_ep4_runtime_cost_probe PACK PLE CONTEXT BULK IDS_TEXT SAMPLES_PER_BLOCK GGUF...
```

Both probes label the retained C++ upper-middle median explicitly. Raw samples
remain the primary evidence, and readers must also report conventional medians
without changing that native witness. Block ABBA results are distinguished from
the interleaved layer pairs. Neither screen is an AgentOps throughput result.
Fresh own state, live task quality, full prefill cost and filled 350K capacity
remain required before deployment.
