# Stock T1 / UD3.1 / PW2 checkpoint

This checkpoint commits the narrow v4 host admission after the same-policy
state gate. Production is not implied by this commit: canonical main build,
actual byte identity and authenticated cutover are separate retained receipts.
Original I15 T2 remains the rollback until that cutover succeeds.

The model remains original UD Dynamic3.1, HC194 BF16, INT8 KV resident32768,
configured393216/working256K, four gfx906 owners, split10/23/36, static old
profile, ownedPP4096/pipe0, reserves1600/2300 and nativeMTPW2. T1 means48layers
and one pass, no LOOP adapter. Spec6 is verifier capacity, not6drafts.
Role views are defaultOFF; the proposed production config explicitly enables
them with ordinary PW2/spec6/max2. Four static libraries/device code stay I15.

## Measured result and scope

Initial current-I15 stock T1: coldPP377/821/1142/1201/1195tok/s at4/16/64/128/256K;
nativeC04cap51237.22TG, C01cap25640.13TG. Role-view serial ABBA reaches56.31/56.44TG
with identical outputs/state/first logits in its matching gates. Ordinary
default-CPU PW2 control reaches85.075TG onC04cap512 and82.062TG after real append97.
The external profiler slows target decode14.8–16.2%; trace timings are not clean
throughput. Kernel family/owner unions overlap and must not be added as savings.

Stable-feedback heldout C0→N1:344.061582→263.500614s to frozen tests-pass,
−23.414694%; identical10119completion tokens,19turns,23tools and final sources.
Only nondeterministic function addresses/loopback ports in existing test
diagnostics are normalized; all actual next requests/raw outputs are preserved.
Both tasks pass original13+12goldens within original budgets. This is one fresh
pair with existing decode diagnostics, not a confidence interval.

Frozen driver job/lease1 is retained: integer INFO prefill_pipe was compared to
a string. Its strict native comparator also remains FAIL:20/21DONEs differ in
hits/lookups only. Serviced speculative front-stage work is timing-dependent;
source increments its accounting before the final verdict and does not undo
host counters. Actual application, output/MTP/reuse/PP-partition identity and
the separate committed-state gate are the qualified scopes. Raw MTP/stale
physical backing are retained without a universal bitwise claim.

The state gate matches both roles on the same default-CPU PW2 policy:46requests,
all4committed owners, forced nonterminal rollback, STOP/decode+PP/drain/reset,
live continuation/remount10258, physical boundaries244/10260,64K and256K.
Its observer timing is not performance evidence. See root-qualification.json
and the complete raw archive for exact source/ELF/policy identity.

## Quality and rejected directions

Identical C0/N1 logit-bias model fixes pass12goldens but retain outer-shape,
unhashable-error and signed-zero cache defects on separate probes. No perfect
model correctness is claimed. Original default-PW2 routing suite passes2/3:
runconfig reaches12turns without post-edit tests. SerialT1's old3-task total is
466.217s versus historicalI15T2 333.920s with different model trajectories;
there is no current matched3-task PW2 total or claim of T2 productivity parity.

Pipe768 reduces PP on selected fixed prompts but changes trajectories and
increases heldout tests-pass wall8.641837%, with3141more completion tokens.
Its logit fix passes additional probes; that quality observation does not
make it a speed win. Keeppipe0 for this baseline. OwnedPP8192 lost residency
and regressed actual PP/decode; the source/receipts remain in the goal journal.

New T1 profile replaces2231resident pairs while preserving the complete old
layer order,15944slots and requested slot bytes. Offline leave-one-task-out
miss predictions improve39–56%; hardware benefit is still unmeasured. HCshort
transplant passed a separate serial shadow/state gate; clean PW2 performance
is pending. Neither is included in this runtime baseline.

## Reproduction

Use the existing NC/MI50 route, selected-production exclusive lease and actual
recovery protocol. All immutable packets/run records for the selected stages
are under raw/, with SHA receipts. analysis/, replay/ and reviews/ retain root
and independent analyses. runtime-identity/ pins source/configure/libraries,
build identity and the scoped root proof. placement/ contains the new profile,
its original control and exact allocation/source analysis.

Run replays on NC with python3 -B, using the original A directory:
/home/opencode/ai/strata-mi50-lain/artifacts/ud-loopfast-20261203.
The raw archives include frozen launch/observer sources. Do not edit them or
replace failures with corrected summaries. The full goal journal retains all
other positive/negative receipts. After firstT1promotion, version every older
I15-restoring experiment lease before another GPU launch.

Still open: sustained256/512-token medium/long-context decode and coding,
clean current-policy coldPP/context grid, new routing placement on hardware,
existing short-known PP4, HC performance and measured memory-lifetime donors.
