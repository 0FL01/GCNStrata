#!/usr/bin/env python3
"""Append explicit actual T1 production evidence, excluding recursive source diff/weights/ELFs."""
from pathlib import Path
import hashlib,json,re,shutil
A=Path('/home/opencode/ai/strata-mi50-lain/artifacts/ud-loopfast-20261203');G=Path('/home/opencode/ai/GCNStrata-ud-loopfast-20261204')
D=A/'t1-pw2-release-preparation-v1';C=D/'canonical-9b506394674a';K=G/'bench/results/2026-12-05-gfx906-ud-stock-t1';O=K/'production-r1'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text())
assert sha(K/'MANIFEST.json')=='65e0e2b641d29dba05ed86dd06cbd1e7cf043b5916f9affc2a48d5673b0eebfa'
for n,m in read(K/'MANIFEST.json')['files'].items():assert sha(K/n)==m['sha256'],n
assert not O.exists();assert sha(G/'src/program/generate.cpp')=='5ae295aa2fbb0ed20b69971da9d97aca49dea8df5c48d7d392b3a689afb19934'
dep=read(D/'actual-deployment-readback.json');assert dep['status']=='ROOT_SELECTED_STOCK_T1_ACTUAL_DEPLOYMENT_REPLAY_PASS'
assert dep['deployed_sha256']=='2292131d49b24255022faffd3686c7bab1c49cb2e7d566c30bcc619e7fe98133'
copies=[]
def cp(p,n):copies.append((Path(p),O/n))
for n in ('root-qualification.json','actual-build-readback-v2.json'):
 src=D/n if n=='root-qualification.json'else C/n;cp(src,n)
for n in ('actual-release-readback.json','actual-deployment-readback.json','production-tools-inputs.json','production-tools-staged.json','operation-prepare-launch.json','operation-promote-launch.json'):
 cp(D/n,n)
for folder,target in ((D/'actual-release','release'),(D/'actual-deployment','deployment'),(D/'production-tools-9b506394-v1','production-tools'),(C/'actual-build-v2','canonical-build-v2'),(C/'failed-build-v1','preserved-build-v1-failure'),(C/'build-tools-v2','canonical-build-tools-v2'),(C/'tools','canonical-build-tools-v1')):
 for p in sorted(folder.iterdir()):
  assert p.is_file()and not p.is_symlink();cp(p,target+'/'+p.name)
for n in ('source-inputs.json','source-inputs-v2.json','remote-build-launch.json','remote-build-launch-v2.json'):
 cp(C/n,'canonical-inputs/'+n)
for n in ('manifest.json','canonical-selection.json','configure.json'):
 cp(C/'payload'/n,'canonical-inputs/'+n)
for folder,target in ((A/'t1-selected-pw2-lease-r1-v2','selected-T1-lease'),(A/'t1-pw2-postpromotion-lease-draft-v2','selected-T1-lease-source'),(A/'t1-selected-operator-source-v1','actual-operator-source')):
 for p in sorted(folder.iterdir()):
  if p.is_file():cp(p,target+'/'+p.name)
names=('prepare_t1_pw2_production_tools_v1.py','stage_t1_pw2_production_tools_v1.py',
 'stage_t1_pw2_canonical_build_v1.py','prepare_t1_pw2_canonical_build_v2.py','stage_t1_pw2_canonical_build_v2.py',
 'collect_t1_pw2_failed_build_v1.py','collect_t1_pw2_canonical_build_v1.py','collect_t1_pw2_canonical_build_v2.py',
 'launch_t1_pw2_production_operation_v1.py','collect_t1_pw2_release_preparation_v1.py','collect_t1_pw2_deployment_v1.py',
 'prepare_t1_pw2_postpromotion_lease_v1.py','prepare_t1_pw2_postpromotion_lease_v2.py',
 'review_t1_pw2_canonical_build_v2.py','update_goal_t1_production_r1_v1.py','stage_t1_production_r1_checkpoint_v1.py')
for n in names:cp(A/n,'replay/'+n)
for n in ('t1-pw2-canonical-build-v2-independent-source-review.json','t1-pw2-release-preparation-v1-independent-review.json',
 't1-v4-main-commit-receipt.json','t1-v4-main-push-receipt.json','t1-goal-production-r1-update.json'):
 cp(A/n,'reviews/'+n)
# These original preparation sources remain separate from the amended canonical observer.
for n in ('prepare_source_t1_v4.py','release_contract.py','README_RU.md','PW2_REVIEW_RU.md','draft-provenance.json','input-check.json','routing-outcome-draft-amendment.json'):
 cp(D/n,'original-preparation/'+n)
rx=[re.compile(x)for x in (rb'-----BEGIN (?:OPENSSH |RSA |EC |DSA )?PRIVATE KEY-----',rb'\bBearer\s+[A-Za-z0-9._~+/\-]{24,}',rb'\bsk-[A-Za-z0-9_\-]{28,}',rb'\bgh[pousr]_[A-Za-z0-9]{30,}',rb'\bgithub_pat_[A-Za-z0-9_]{40,}')]
assert len({str(t)for _,t in copies})==len(copies)
for p,t in copies:
 assert p.is_file()and not p.is_symlink()and p.stat().st_size<20000000,p
 assert p.name not in ('.env','strata','source.diff')and not p.name.endswith('.a'),p
 b=p.read_bytes();assert not any(r.search(b)for r in rx),('credential pattern in path',str(p))
 t.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,t);assert sha(t)==sha(p)
summary={k:v for k,v in dep.items()if k!='files'};summary.update(schema='stock-t1-production-r1-checkpoint-v1',
 original_scope_and_frozen_failures_preserved=True,source_archive_not_duplicated_in_git=True,
 canonical_source_archive_sha256='eee70e362560068316bbfc625402335fe18a264d499a6a5de6ce99c993ec4258',
 current_performance_measurements_are_predeployment_same_ELF=True,RnD_active=True,next_experiments=['HC short clean ABBA','T1 placement ABBA','KNOWN_PP4','sustained medium/long decode'])
(K/'PRODUCTION_R1_CHECKPOINT.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n')
doc='''# Qualified stock T1 production R1

**Production now selects ordinary stock T1 at runtime commit
`9b506394674ac6165c06005c78295221365a50fa`, ELF
`404b3d414bf4e18f9c48c631ced8c4703b706641cb1c7fa834a728ab3fe819fb`.**
The earlier PW2 checkpoint is an immutable predeployment checkpoint. Its pending
selection statements describe that earlier state. This receipt records the actual
canonical build, immutable release and authenticated production cutover.

## Runtime and qualification scope

Original UD Dynamic3.1 weights, HC194 BF16, INT8 KV/resident32768, nativeMTPW2,
configured393216 and qualified semantic working256K. Stock48layers/four owners,
split10/23/36, ordinaryPW2/spec6, native CPU role views, default CPU grouping,
ownedPP4096/pipe0, static15944slots and reserves1600/2300MiB. No LOOP adapter,
T2 snapshots or system/clock/voltage changes. Sampled coupled PW2 remains off;
supported sampled requests may use the existing serial native-MTP fallback.

The original same-policy state and heldout gates remain in PW2_BASELINE.md and
the raw archives. This qualifies a stock runtime and exact host optimization.
The routing suite's runconfig turn limit, inherited stock-model semantic defects,
strict asynchronous cache-accounting comparator failure and original observer
failures are retained. No all-task-perfect or T2 AgentOps superiority claim.

## Actual build and selection

The published Git tree materializes5244files, with complete path/mode/byte checks.
ELF is byte-identical to the qualified isolatedv4; all nine static archives match
I15 and isolatedv4. The first canonical builder expected only four archives and
returned1 after linking the correct ELF. Its original failure/log/source/identity
receipts are preserved. Versioned observerv2 pins all nine names and hashes and
retains the original four-library ABI. Independently reviewed v2build took26.908s,
passed, used noGPU/network and left the selected I15 process unchanged.

Release preparation copied canonical engine/server/frontend and retained pinned
original assets. Cutover used exclusive GPU lease, idle/STOP/drain, atomic compose
selection and automatic I15 recovery on failure. It completed deploy0/job0.
Before/after-smoke and extra rootlive selected identity matched. Authenticated
HTTP/alias passed, unauthenticated API returned401, sampled output19tokens/stop,
reasoning budget32/max128 produced visible content/length128; quoted tool-markup
token count69 versus legacy66 matched the selected parser policy.

Release:
`/home/radneon/strata/releases/gfx906-ud31-stock-t1-pw2-r1-9b506394-20261205`.
Qualificationb54a35d8, configb6bc36d5, compose3ca29cf1, deployed2292131d.
Full digests and raw logs are in PRODUCTION_R1_CHECKPOINT.json and production-r1/.

Explicit I15 rollback compose:
`/home/radneon/strata/compose.yaml.before-stock-t1-9b506394-deploy-stock-t1-9b506394-v1`.
Rollback ELFde30a73d. It is an explicit contingency; new experiment leases bind
actual T1 deployment/config/compose/tools and restore T1. The actual operator
diff was reviewed before binding. Failed STOP on an active service cannot force
stop it in the new experiment lease; owned cleanup requires CID/name/label proof.

## Measurements and next experiments

Initial ordinary I15 coldPP4K377.02/16K821.27/64K1142.48/128K1201.07/256K1194.83.
Initial C04cap51237.22TG, C01cap25640.13TG. Matched serial role-view ABBA reached
56.31/56.44TG. Same current defaultPW2 candidate clean C04cap51285.075TG and
append97cap12882.062TG; these are predeployment same-ELF measurements, not new
live-production performance samples. No longPP speedup is attributed to role views.
Matched defaultPW2 heldout tests-pass344.061582→263.500614s(−23.414694%), identical
10119completion tokens/19turns/23tools/finalfiles, single fresh pair/noCI.

R&D continues with clean HCshort and T1routing-placement ABBA, known-row pipeline,
sustained medium/long256/512 output and the next measured critical-path hypothesis.
Neither2000PP/100TG nor T2 AgentOps productivity has been reached or claimed.

## Reproduction and evidence

The root artifact directory on NC is
`/home/opencode/ai/strata-mi50-lain/artifacts/ud-loopfast-20261203`.
Its t1-pw2-release-preparation-v1 directory retains the exact source archive
eee70e36/source manifestb9ee3fd8 and all original packets. This Git checkpoint
stores the complete canonical manifest, selection/configure receipts, builder
sources, original failure, successful build, release/config/compose/deployment
receipts, actual selected-lease kit and reviewed operator source. It deliberately
omits recursive source.diff, weights and ELFs from the repository. The exact
Git commit supplies the runtime source; full archive hashes bind remote builds.
Every included file is covered by MANIFEST.json. Production secrets are absent.
'''
(K/'PRODUCTION_R1.md').write_text(doc)
readme=K/'README.md';readme.write_text(readme.read_text()+'\n\n## Actual first T1 deployment\n\nSee [PRODUCTION_R1.md](PRODUCTION_R1.md) and [PRODUCTION_R1_CHECKPOINT.json](PRODUCTION_R1_CHECKPOINT.json) for qualified9b506394/ELF404b3d41, actual HTTP/identity receipts, explicit I15 rollback and versioned T1 recovery. Earlier checkpoint statuses are historical. R&D continues.\n')
files={str(p.relative_to(K)):dict(sha256=sha(p),bytes=p.stat().st_size)for p in sorted(K.rglob('*'))if p.is_file()and p.name!='MANIFEST.json'}
(K/'MANIFEST.json').write_text(json.dumps(dict(schema='t1-checkpoint-files-v1',files=files),indent=2)+'\n')
receipt=dict(status='T1_PRODUCTION_R1_GIT_CHECKPOINT_STAGED_NOT_COMMITTED',new_files=len(copies)+2,files=len(files),bytes=sum(m['bytes']for m in files.values()),manifest_sha256=sha(K/'MANIFEST.json'),runtime_commit=dep['commit'],deployed_sha256=dep['deployed_sha256'])
(A/'t1-production-r1-checkpoint-stage-receipt.json').open('x').write(json.dumps(receipt,indent=2)+'\n');print(json.dumps(receipt))
