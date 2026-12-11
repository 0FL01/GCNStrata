# C retirement contract — independent review

## Conclusion

The retirement lambda discards `drain_pipeline()`'s Boolean result before calling `Pools::end()`. This is a local error-handling/contract weakness worth making explicit before production integration. **It is not a demonstrated unmap-before-drain defect in this frozen candidate's admitted HC T1 path, and it is not evidence for the observed cap512 output mismatch.**

The exact compiled HC T1 implementation either completes every owner drain, terminates on a failed device/stream operation, or rethrows only after completing the owner drains. A `false` return in that branch reports a joined successor's unsuccessful computation; it does not report an outstanding or failed stream synchronization. Normal `Prefill::run()` already propagates its primary `drain_ok == false` before retirement.

## Exact source and build scope

- Candidate ELF: `927af2df74d3e69beaeef449d13737f1bd0b588761903f68c12bddb2d985cf80`.
- Actual candidate prefill source: `a18866da50679f5a233645203b18095fceb35c5cb95cf61e59cc638730ad1575`.
- VMM header: `26217c8e209b9627418a7811dd13d754d97d779c8f39d90ed0111efbc0790611`.
- Actual HC header: `fd4150d76d1223e693cda5554dfbeb0a1c95b2baeddcaa03295f7817fefc7ff6`.
- Actual compile/readback receipt: `t1-qengine-c-retirement-actual-source-readback-v1.json`, SHA `895a5ffbc8e24c1f276f0ab0055f88eb367c53e1b1b766cb86b8599d6513dcca`.

Read-only inspection of actual `flags.make` and `build.make` confirms `STRATA_HC_BF16_N4_BUILT=1`, `STRATA_HC_F16_EXACT_BUILT=1` and `STRATA_HIP_GFX906=1` for the prefill host translation unit. This analysis therefore does not substitute the weaker generic drain branch for the branch actually compiled and admitted.

## Control flow establishing the present invariant

1. Before arming the retirement guard, `Prefill::run()` requires exactly four owners. Every owner must have enabled staging and `hc_n4_t1_short`; serial/hand-in roots and peer/helper prefill are rejected. The prior chain drain is checked before any mapping change. These checks occur in candidate prefill lines5703–5716.
2. The HC T1 branch of `drain_pipeline()`, lines5591–5617, first visits the complete owner chain and calls `get()` on every valid successor future, including after an earlier false return or exception. It then visits every owner again under checked `DeviceScope` and checks `cs`, `copy` and `kv_copy` synchronization separately. A failed synchronization calls `hc_n4::fatal`; owner selection/restoration failures also terminate.
3. Only after all stream checks can this branch return `ok`, or rethrow a saved successor exception. `ok=false` is set by a successor's `run_impl()` returning false or throwing. The exception case cannot return false to the retirement lambda: the lambda catches it and invokes `t1_stage_backing::fatal` before unmapping.
4. Successor futures execute `run_impl()`; they do not execute public `run()` and do not own another retirement guard. Future completion therefore joins the work-submission body. A joined successor can have handed work to a later owner; the complete-chain future loop subsequently joins that owner too.
5. On the normal path, `run()` calls and stores `drain_pipeline()` before dismissing the HC unwind guards. It returns false for a failed body or failed primary drain, and returns true only after both succeeded. Between that successful drain and the retirement destructor are logging and result selection, not another native/GPU work submission.
6. On exceptional unwind, the later-declared HC drain guards run before `phase_retirement`. Their `DrainOnExit` terminates if its drain returns false or throws. No failed exceptional drain is silently converted into a successful request.
7. `Pools::end()` itself has no drain. It relies on its caller, selects the owner, and performs checked unmap/release operations. `map_rows()` explicitly synchronizes the initialization stream after all four memsets. There is no unobserved initialization-stream fence missing in this header.

Consequently, a real successful public `run()` cannot reach `Pools::end()` after a newly false retirement drain with outstanding work under the inspected contracts. On an unsuccessful body/STOP path, a false successor result can still leave the chain fully drained and safe to retire; public `run()` retains its false result. This is a source-derived conclusion, not a fault-injection or hardware drain-event proof.

## Narrow correction for future integration

The local retirement contract should avoid discarding a result. The smallest fail-closed form is to test the retirement drain and terminate before unmapping if it returns false, with a specific diagnostic. This encodes the intended dependency explicitly and prevents a future change to `drain_pipeline()` semantics from silently weakening physical lifetime safety. A distinct helper returning only a proven synchronization outcome would express the contract more precisely, but is unnecessary for this bounded prototype.

This recommendation changes source and therefore requires a new candidate build/ELF and corresponding receipts if applied. No frozen source, runtime, packet or goal was modified by this review. The current bounded-cap diagnostic can still investigate the original ELF; it must retain the clean failure.

## Relationship to the observed failure

The clean experiment completed32 native requests with natural QUIT and retained the original exact-output FAIL in one ON cap512 request. The ignored Boolean alone does not establish a path from any of those successful requests to premature unmapping. No failed owner-drain or new work submitted after the primary successful drain has been demonstrated. The first token divergence at output index2 must remain unclassified until actual state/logit or scheduling evidence distinguishes its cause.

No build, GPU experiment, lease, STOP, Docker action, production change or code modification was performed. Only read-only source/build inspection and this new review artifact were produced.
