# Qwen4 gfx906 R1 — public native qualification checkpoint

The matched native comparison reaches **2326.91 PP at 32K** and
**2628.44 PP at 64K**, gains of **19.10%** and
**18.68%** over the same executable with candidate controls omitted.
The 4000 PP research direction remains open. This native checkpoint was followed
by successful HTTP, vision and actual production qualification. See the
[service and production result](HTTP_VISION.md); R1 is now the qualified baseline.

The machine-readable [receipt](native.json) contains only public source/ELF
identity, model geometry, logical execution policy, public numeric controls and
aggregated/per-length measurements. [Export policy](EXPORT_POLICY.md) defines
the publication boundary. The owner retains complete operational and request
evidence privately.

## Identity and comparison

Both variants use source `20f1deab2a8a4a180417363cc766913a901f1d10` and ELF SHA256
`5884471adc7c97cd26f26bbf8cde046ffcb5ad921cd4d569b21f1783d81523ce`. Source for the qualified runtime is available at
[the canonical commit](https://github.com/0FL01/GCNStrata/tree/20f1deab2a8a4a180417363cc766913a901f1d10).
The model remains Qwen4-35B-A3B UD-Q4_K_M on four gfx906 GPUs with 16 GiB each,
all 10240 experts resident, INT8 KV and context capacity 350000.

The native qualification uses a prefill cap of 4096, four pipeline stages,
pipeline windows 0, startup prefill-pipe cost ratio 512 and no per-request pipe
override. The ratio is not a 512-token chunk size. Greedy sampling, fixed seed
and adaptation disabled make the exact trajectory comparison meaningful.
Decode remains spec4/max_t4; the candidate's eight-row grouping is prefill-only.
The shared MTP-stage0 control does not move the drafter under pipeline windows0.

This is the qualification cache profile: prompt-cache4 and conversation-cache
2048 MiB / three slots. Cold rows assert zero reused prefix tokens. The selected
HTTP policy used an implicit pipe0/cache0 profile; this native receipt must not
be presented as a measured production HTTP gain. That comparison will use the
same rendered IDs and a separately recorded startup policy.

## Clean measurements

The repeated order is baseline/candidate/candidate/baseline. It covers five
cold lengths and 19 recorded AgentOps requests per repetition, 96 requests in
total. Cold requests produce 512 tokens. Rates below are the per-variant median
of two observations; first-use capture costs in short initial requests remain
inside request time and are not steady-state claims.

- 256 input tokens: 167.75 → 200.01 PP (+19.23%); decode 63.41 → 62.68 t/s.
- 2048 input tokens: 958.62 → 1211.09 PP (+26.34%); decode 67.95 → 67.87 t/s.
- 8192 input tokens: 1492.79 → 1777.45 PP (+19.07%); decode 63.37 → 63.29 t/s.
- 32768 input tokens: 1953.83 → 2326.91 PP (+19.10%); decode 63.43 → 63.36 t/s.
- 65536 input tokens: 2214.78 → 2628.44 PP (+18.68%); decode 64.06 → 63.99 t/s.

Separate long-context qualification uses one cold observation per variant and
128-token decode trajectories, plus short replay controls:

- 131072 input tokens: 2239.88 → 2634.51 PP (+17.62%); decode 48.15 → 50.60 t/s.
- 349000 input tokens: 2031.18 → 2295.81 PP (+13.03%); decode 48.20 → 48.18 t/s.

Exact generated IDs and draft counters pass in both clean suites. The 512-token
decode guard at 32K/64K changes median decode throughput by about -0.11%; the
long cases are shorter decode screens, not an unlimited-duration claim.

The 17 append requests per AgentOps sequence aggregate to
**808.01 → 994.46 fresh-token PP**
(**+23.08%**). This is total fresh tokens divided by total native
prefill time across two repetitions, not an average of unrelated request rates.
The public receipt contains aggregate fresh/reused/generated counts and times;
it does not disclose request identities, text, per-turn hashes or trajectories.
This is exact recorded-input replay, not live agent time-to-correct-result.

## Correctness scope

Three diagnostic variants complete 111 lifecycle requests. The 108 applicable
requests provide four-owner committed-state observations (432 owner records).
Each variant's partial-prefill STOP has no committed state frame; reset and
continuation are independently checked. Park/restore readback, PP4 disk
save/restore refusal, STOP and subsequent requests pass their retained gates.

The separate prefill4/prefill8 comparator passes 36 cases through cold64K for
the legacy MTP raw observer range on the physical owner. This is not a claim
about first-step logits or every inactive byte of complete physical state.
Observer-enabled state runs are excluded from clean performance figures.

## What changed and what remains open

The accepted bundle combines the QSA path, exact GDN head recurrence, resident
MMQ with full-group scheduling, exact HC down/injection and prefill-only MTP8.
Its control values are explicitly allowlisted in `native.json`. The final
same-ELF comparison measures the combined gain; it does not allocate that gain
among components or add percentages from earlier screens.

Compact MMQ grids, a universal fixed tile width and several direct/fused HC
variants did not justify inclusion in this release. Donor integer/FP16 paths
use different representations or backend assumptions and remain outside the
accepted exact path. Independent GU/down tile selection, resident launch
grouping, dense projection kernels and pipeline/MTP scheduling remain testable
directions. Further research follows the qualified release and a fresh profile.

Native elapsed PP/TG counters are request timings. Overlapping GPU intervals
are never summed and presented as wall time. The subsequent
[service and production receipts](HTTP_VISION.md) record the completed service
gates and rollout. The native JSON remains the original historical checkpoint.
