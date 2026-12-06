# Stock T1 KNOWN R3 — actual production rollout

Qualified policy-only successor to HC R2. Published canonical source d3d6d78cf139495a93c4ebeeaf8a603375d0d8ae was configured/built from its complete Git archive. Actual ELF322c3e3c, all9libraries and N4 are byte exact R2. Only production policy delta is STRATA_KNOWN_PP4=1, original admission7..64rows, verifierwidth6/credit4. Original UD3.1/HC194BF16/INT8KV, budgets, placement15944, split10/23/36, ownedPP4096/pipe0, reserves1600/2300 remain.

Actual idle STOP/drain/start completed, deploy.exit0. Independent root live readback matches before/after authenticated HTTP smoke: native PID2524127 at selection, exact args/environment/readonly mounts, healthy/idle/authenticated/unauth401, KNOWN1. The selected R3 lease restores R3; historical R2/R1/I15 leases are not valid for new experiments. Explicit immediate production rollback is R2; automatic historical fallback is forbidden in the experimental lease.

The preceding rd-known-r3-20261206 checkpoint contains qualification:58main state +40partialSTOP +36cleanABBA +heldoutAgentOps/semantic replay. Append32 PP1511.90→1264.35ms and requestwall2441.87→2196.86ms, both pairs positive. Its68naturalEOSoutputs are not sustained decode. AgentOps tests-pass264.563049→261.438545s,19turns23tools/fullnativehistoryexact; zeroKNOWNhits both arms means nonregression, not attributable speedup. Old logit21/29 and SAVE16/16 unchanged. Long-context64K/128K/256K measurements remain the prior R2 matrix; no fresh matrix or target2000PP/100TG claim.

Raw archives are kept at the recorded server artifact root, with hashes in the three archive receipts. The canonical archive includes the launcher admission failure; transport timeout and nested newline failures have separate raw hashes. These occurred before source/build or compiler respectively; immutable frozen source/builder and strict admission were retained. No production request was stopped for a benchmark.

The new C hold/dynamic prototype remains separate and unqualified. Its previous output divergence and nonfinite reset remain failures. R3 production contains none of those C changes.

artifact-index.json binds every copied receipt/tool by SHA256. selected-R3-lease/ is the actual frozen recovery kit. production-tools/ reproduces immutable release preparation and normal idle cutover with immediateR2 rollback. Do not execute historical experiment scripts from old goal sections.
