# Goal: indexed PLE predecessor lookup without changing token history semantics

Status: complete
Source: user2026-09-11 research C.1 and execution request. Shared baseline/safety/workload: `2026-09-11-next-incremental-optimizations.md`.

## Objective / constraints
Port the minimal #28040 mechanism, preserve predecessor token arrays and PLE hash inputs, measure mechanism cost and64k warm TG. Adopt at reproducible approximately>=2% benefit with correctness intact; otherwise record measured rejection and retain previous runtime. No PLE row cache/placement/NUMA changes. MTP2, ranked112/2, graphs-off and all frozen parameters remain fixed.

## Required outcomes
- R1 donor/local semantics understood and exact rollback saved.
  - Source: C.1 source/duplicate-position warning and runtime workflow.
  - Acceptance/evidence: diff and mutation-path review plus nonsecret configs/source/image/fixture manifest.
  - Status: verified
  - Evidence: upstream merge object available locally and two-file diff reviewed; new canonical worktree `/home/bench/src/mx-llama.cpp-ple-history`, branch `perf/ple-history-index`. Exact runtime/fixtures saved in `/home/bench/llama-backups/20260911-ple-history`, hashes match original arrays. Model loaded/slot/GPU idle before transitions. Donor's always-highest duplicate tie is NOT copied: indexed lookup preserves first cell below window, last inside window, and original cross-stream ordering.
- R2 focused correctness and mechanism validation.
  - Source: C.1 correctness/memory gates.
  - Acceptance/evidence: indexed vs old-scan arrays (and identical hash inputs) on start/gaps/duplicate positions, seq rm/cp/keep/add/div, cell save/restore, prefix reuse, accepted-prefix0/1/2; measured lookup+mutation cost/metadata growth. Preserve old fallback where donor duplicate tie semantics differ.
  - Status: verified
  - Evidence: `tests/test-ple-history.cpp` uses weightless real KV cache + production get_prev_tokens, comparing old scan oracle and EOS-cut hash inputs. Both baseline and candidate binaries pass start/gaps/duplicates/NULL IDs, seq cp/rm/keep/add/div, contiguous/scattered cell restore,0/1/2 accepted-prefix simulation, four-token prefix reevaluation and deterministic randomized mutations. At65536 cells, production scan takes16108–16121us/call for shapes1–3; indexed path0.481/0.895/1.323us. Populate65536 metadata: baseline22.162ms, candidate23.217ms (single micro-observations, not runtime throughput). Source and logs retained; no new GPU allocations or mathematical changes.
- R3 A/B/B/A and decision.
  - Source: C common method/C.1 primary metric and adoption gate.
  - Acceptance/evidence: same exact16k/64k fixture blocks,64k primary endpoint, raw PP/TG/wall/tokens plus current mechanism evidence. Additional paired runs for borderline/inconsistent result; no profiler contamination or token-level pseudo-replication.
  - Status: verified
  - Evidence: image-only A/B uses baseline12861e50398f and candidateea9f63909a90c799b21a4405ffe388e9d206f1cb87efa4b9e515d52e9faf561e. A/B/B/A completed24 requests; `comparison.json`:16k warm A13.032786/B13.394905 (+2.7785%, paired+3.2672/+2.2922);64k A7.330010/B7.828310 (+6.7981%, paired+7.7329/+5.8691). All six output token arrays/content match across all four blocks. PP unchanged (~97.3s/~505.4–506.0s). No profiler/per-step logging in timing series. Separate runtime profile confirms target getter18227.204→2.499us/call,6455.468→0.885us/committed token,34 target generation calls (one shape2,33 shape3),96 output,g2.823529; identical predecessor hashes/call shapes/upload7383603200B/routes48480/hits22487. No draft getter calls. Mechanism evidence is not throughput-series data.
- R4 qualified release or rollback and published outcome.
  - Source: user deploy profitable solution; repository publication requirement.
  - Acceptance/evidence: candidate normal MTP/all-reject/stream/cancel/tools/retrieval and state checks, final loaded/idle/health and config/image association; commit source and update campaign baseline only after passing. Rejected candidate isolated and last accepted runtime restored.
  - Status: verified
  - Evidence: `qualified.json`, `qualification.json`, `all-reject.json`: API stream/cancel/tools,64k retrieval, forced16k/96-output94 drafts0 accepted passed; preload/per-step telemetry/synthetic rates removed and normal MTP acceptance/loaded health/idle checked. Runtime B retained. Implementation176027069644c79a7f63ff7158664ba68ab46ce6 plus FEATURES.md published to canonical origin/master02e853a44e2a47691069b60be46f66b786d25ef5, sync0/0; feature also pushed. Runtime sources identical to tested image; documentation-only delta after implementation.

## Change envelope
`src/llama-kv-cells.h`, `src/llama-kv-cache.cpp`, nearest/new focused tests and test registration. Dedicated diagnostic instrumentation/harness allowed only for the stated evidence; no persistent service/new dependency or new GPU operation. Donor mergeb356fa2624643b6d5753162ae43efff8cdd4d8cb, reported head db997ff129bf5b982f2cb3eec204edcb5ca5de00; verify exact diff before adapting.

## Current checkpoint
Closed: PLE adopted, published and now the campaign baseline. No more PLE runs scheduled. Rollback remains exact starting image/config snapshots in the artifact directory, via guarded controller. Continue only the next independent campaign atom, not this completed goal.

## Ledger / completion
- R1–R4 verified. Starting source66bff31; final master02e853a44. Runtime A/B/B/A supports+6.7981% at64k, mechanism isolated and required qualification passed. No GPU allocations or KV-format/MTP/cache-policy changes. Source diff-check/tested-file hashes and master publication verified. Final status complete.
- Memory diagnosis: B-2 transiently filled8GiB swap at08:08:00–03Z DURING MODEL LOAD (~71s after container start), before first KV/index allocation logs at+170.7s and before first measured request08:09:49Z. Kernel logged KFD restore-userptr workqueue CPU hogging, no Oops shown in that interval. `B-2-memory-phase.json` correlates response file mtime-minus-wall with1Hz samples: all warm intervals have constant153960/153964KiB swap occupancy; full64k PP differs by4KiB only. No pswpin/out was captured, so do not claim zero swap traffic; no observed timing-phase swap-growth contamination. B-1 same image did not show this spike. Root driver/loader cause not proven or fixed; guard retained and startup peak explicitly reported, not attributed to PLE metadata. Current later vmstat sample had0si/so; this is not retrospective proof.
