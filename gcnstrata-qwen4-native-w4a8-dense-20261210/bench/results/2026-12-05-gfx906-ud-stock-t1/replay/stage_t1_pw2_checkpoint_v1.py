#!/usr/bin/env python3
"""Append explicit reviewed PW2 receipts to the existing Git checkpoint; no commit/push."""
from pathlib import Path
import hashlib,json,re,shutil,tarfile
A=Path('/home/opencode/ai/strata-mi50-lain/artifacts/ud-loopfast-20261203')
G=Path('/home/opencode/ai/GCNStrata-ud-loopfast-20261204');D=G/'bench/results/2026-12-05-gfx906-ud-stock-t1'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text())
assert sha(D/'MANIFEST.json')=='3503bf011c6ee61762437f8843713d02cc2c76d0362db10d472bfc46f7670278'
for n,v in read(D/'MANIFEST.json')['files'].items():assert sha(D/n)==v['sha256'],n
assert sha(G/'src/program/generate.cpp')=='5ae295aa2fbb0ed20b69971da9d97aca49dea8df5c48d7d392b3a689afb19934'
state=read(A/'t1-pw2-default-roleview-state-v1-root-analysis.json')
assert state['status']=='ROOT_T1_DEFAULT_PW2_ROLEVIEW_STATE_FUNCTIONAL_PASS'
feedback=read(A/'t1-pw2-feedback-pipe-heldout-v1-root-analysis.json')
assert feedback['status']=='ROOT_T1_DEFAULT_PW2_STABLE_FEEDBACK_RUNTIME_AND_TESTS_PASS'
proof=A/'t1-pw2-release-preparation-v1/root-qualification.json'
assert read(proof)['status']=='STOCK_T1_PW2_RUNTIME_BASELINE_ROOT_VERIFIED'
archives={
 't1-pw2-default-profile-v2':'8407eefb8c97f7b366b9a9ad6976b2d2dea25f98448b7121f914e3f3f02510ac',
 't1-pw2-default-agentops-routing-v2':'1d5f98810cf85f4edc7a0f06724d7e54f325978c601fddd7ca374654e8cf6a05',
 't1-pw2-feedback-pipe-heldout-v1':'a32ac358adeb3cff0159ca20361c39922cb96f9fe358dc904e8f2e608b207085',
 't1-pw2-default-roleview-state-v1':state['archive_sha256'],
 't1-pw2-iq1-boundary-v2':'490d4fa3d0895a4e83792ddb9d270ceb29c7e90f19531f8053eb2c4e2e6c59f7',
 't1-pipe-agentops-calibration-v2':'9d5ad57735e518c7056f0bae3e9691c963b42ce1bdb8466ba336b787028bacd1',
 't1-pw2-http-budget-screen-v1':'945e5dc02f8a88e5f640d5d78fccfa3c8a518075e2841916e0ec16ab65d632bb'}
copies=[]
for name,digest in archives.items():
 p=A/(name+'-receipts.tar.gz');r=A/(name+'-archive-receipt.json');j=read(r)
 assert sha(p)==j['sha256']==digest and p.stat().st_size==j['bytes']
 assert p.stat().st_size<100*1024*1024
 copies.extend([(p,D/'raw'/p.name),(r,D/'raw'/r.name)])
groups={
 'analysis':['t1-pw2-default-profile-v2-root-analysis.json','t1-pw2-default-profile-v2-trace-analysis-root.json',
 't1-pw2-default-profile-v2-correlation-scope-root.json','t1-pw2-default-agentops-routing-v2-root-analysis.json',
 't1-pw2-feedback-pipe-heldout-v1-root-analysis.json','t1-pw2-default-roleview-state-v1-root-analysis.json',
 't1-pw2-iq1-boundary-v2-root-analysis.json','t1-pipe-agentops-calibration-v2-root-analysis.json',
 't1-pw2-http-budget-screen-v1-root-analysis.json','t1-heldout-feedback-qualification-v2-root-analysis.json'],
 'replay':['analyze_t1_pw2_default_profile_v2.py','t1_pw2_profile_signed_tail_intervals_v1.py',
 'analyze_t1_profile_correlation_scope_v1.py','analyze_t1_pw2_default_routing_v2.py',
 'analyze_t1_feedback_pipe_root_v1.py','review_t1_feedback_pipe_result_v1.py',
 'probe_t1_feedback_pipe_semantics_v1.py','analyze_t1_pw2_default_roleview_state_v1.py',
 'review_t1_pw2_default_roleview_state_root_v1.py','assemble_t1_pw2_runtime_qualification_v1.py',
 'analyze_t1_pw2_boundary.py','analyze_t1_pipe_calibration.py','analyze_t1_http_budget_screen.py',
 't1_diagnostic_feedback_v1.py','t1_feedback_evidence_v1.py','prepare_t1_profile_transplant_v1.py',
 'review_t1_profile_transplant_v1.py','stage_t1_pw2_checkpoint_v1.py'],
 'reviews':['t1-pw2-feedback-pipe-heldout-v1-independent-result-review.json',
 't1-pw2-feedback-pipe-heldout-v1-independent-semantic-probes.json',
 't1-pw2-default-roleview-state-v1-root-review.json',
 't1-pw2-default-roleview-state-v1-postfreeze-review.json',
 't1-pw2-release-preparation-v1-independent-review.json',
 't1-profile-transplant-v1-independent-review.json','t1-profile-transplant-v1-root-readback-review.json'],
 'runtime-identity':['t1-roleview-i15-runtime-v4-build-receipt.json','t1-roleview-i15-runtime-v4-source-receipt.json']}
for sub,names in groups.items():
 for name in names:copies.append((A/name,D/sub/name))
for name in ['source-pins.json','candidate.patch']:
 copies.append((A/'t1-roleview-i15-runtime-v4'/name,D/'runtime-identity'/('v4-'+name)))
for name in ['analysis.json','allocation-source-proof.json','expert-profile-t1-layer-preserving.bin','inputs/deployed-profile.bin','inputs/native_experts.txt','input-receipt.json']:
 copies.append((A/'t1-profile-transplant-v1'/name,D/'placement'/name))
copies.append((proof,D/'runtime-identity/pw2-root-qualification.json'))
for src,dst in copies:
 assert src.is_file() and not src.is_symlink(),src
 if dst.exists():assert sha(dst)==sha(src),('would overwrite existing artifact',dst)
# Explicit new evidence scan. Report only file names, never a matched credential.
patterns=[rb'-----BEGIN (?:OPENSSH |RSA |EC |DSA )?PRIVATE KEY-----',
 rb'\bBearer\s+[A-Za-z0-9._~+/\-]{24,}',
 rb'\bsk-[A-Za-z0-9_\-]{28,}',rb'\bgh[pousr]_[A-Za-z0-9]{30,}',rb'\bgithub_pat_[A-Za-z0-9_]{40,}']
rx=[re.compile(x)for x in patterns];findings=[];scanned=0
def scan(data,name):
 global scanned
 scanned+=1
 if any(r.search(data)for r in rx):findings.append(name)
for name in archives:
 with tarfile.open(A/(name+'-receipts.tar.gz'),'r:gz')as t:
  for member in t:
   assert member.isfile()and not Path(member.name).is_absolute()and '..'not in Path(member.name).parts
   assert Path(member.name).name not in ('.env','id_rsa','id_ed25519')
   scan(t.extractfile(member).read(),name+':'+member.name)
for src,_ in copies:
 if not src.name.endswith('.tar.gz'):scan(src.read_bytes(),str(src.relative_to(A)))
assert not findings,{'credential_pattern_paths_only':findings}
for src,dst in copies:
 if not dst.exists():dst.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(src,dst)
 assert sha(dst)==sha(src)
summary=dict(schema='stock-t1-pw2-checkpoint-v1',status='RUNTIME_GATES_VERIFIED_CANONICAL_BUILD_AND_CUTOVER_PENDING',
 source_sha256=sha(G/'src/program/generate.cpp'),isolated_ELF='404b3d414bf4e18f9c48c631ced8c4703b706641cb1c7fa834a728ab3fe819fb',
 initial_stock_T1_ELF='de30a73de65a63ce95aed598be750fa5615fc843cd36937e3f8d083eb8494e1a',
 selected_production='I15T2 remains selected until actual canonical build and authenticated cutover',
 initial_cold_PP={'4096':377.0216,'16384':821.2696,'65536':1142.4806,'131072':1201.0707,'262144':1194.8282},
 initial_sustained_native_TG={'C04_512':37.2228,'C01_256':40.1285},
 current_default_PW2_profile_control_TG={'C04_512':85.07527167591638,'real_append97_128':82.06180279523016},
 heldout=feedback['comparisons'],strict_native_accounting_comparator_PASS=False,
 same_policy_state_gate=dict(status=state['status'],requests=46,owners=4,working_context=262144,raw_MTP_bitwise_claim=False),
 quality_limits=read(proof)['production_decision']['known_stock_model_limitations'],
 candidate_profile=dict(sha256='1f7aa0949e310394dba2da8a289184ba1893d77993b06cdb4399492435b0cfcd',
  resident_replacements=2231,total_slots=15944,actual_hardware_gain_measured=False),
 raw_archives={n:read(A/(n+'-archive-receipt.json'))for n in archives},
 new_evidence_credential_pattern_scan=dict(files=scanned,findings=0),production_promoted=False)
(D/'PW2_BASELINE_CHECKPOINT.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n')
doc='''# Stock T1 / UD3.1 / PW2 checkpoint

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
'''
(D/'PW2_BASELINE.md').write_text(doc)
readme=(D/'README.md').read_text();assert '## Later default-PW2 checkpoint'not in readme
readme+='\n## Later default-PW2 checkpoint\n\nSee `PW2_BASELINE.md` and `PW2_BASELINE_CHECKPOINT.json` for the later v4/PW2 scoped runtime qualification, measured results and retained failures. Earlier entries above remain the historical serial/IQ1 record.\n'
(D/'README.md').write_text(readme)
files={str(p.relative_to(D)):dict(sha256=sha(p),bytes=p.stat().st_size)for p in sorted(D.rglob('*'))if p.is_file()and p.name!='MANIFEST.json'}
(D/'MANIFEST.json').write_text(json.dumps(dict(schema='t1-checkpoint-files-v1',files=files),indent=2)+'\n')
report=dict(status='PW2_CHECKPOINT_STAGED_NOT_COMMITTED',files=len(files),bytes=sum(x['bytes']for x in files.values()),
 manifest_sha256=sha(D/'MANIFEST.json'),new_credential_pattern_scan_files=scanned,production_promoted=False)
out=A/'t1-pw2-checkpoint-stage-receipt.json';assert not out.exists();out.write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report))
