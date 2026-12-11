#!/usr/bin/env python3
"""Root source/identity-policy review after reading every callable release script."""
from pathlib import Path
import ast,hashlib,json,sys
A=Path('/home/opencode/ai/strata-mi50-lain/artifacts/ud-loopfast-20261203')
D=A/'t1-hc-release-preparation-v1.draft'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text())
def main():
 assert not sys.flags.optimize;sys.dont_write_bytecode=True
 assert sha(D/'draft-manifest.json')=='944069b712ed29a334cfd3dd19233c741c5cae95070ee4c3c18dfbd7b34ac132'
 manifest=read(D/'draft-manifest.json');assert manifest['draft']and not manifest['frozen']
 for name,pin in manifest['files'].items():
  assert sha(D/name)==pin,name
  if name.endswith('.py'):ast.parse((D/name).read_text())
 host=A/'t1-hc-release-preparation-v1-host-review.json'
 assert sha(host)=='ab32b74a37d77c6808f8fb7daaadaaef4cffd84a87bb5c54eb44e3037ede2796'
 proof=A/'t1-hc-release-preparation-v1/root-qualification.json'
 assert sha(proof)=='7605748f95b0b01f51fcb7c29cf33b3581ddbff6006a795f4440178cc6a6c10e'
 sys.path.insert(0,str(D));import hc_policy as hp,production_common as common,prepare_source_hc_v5 as prepare
 q=hp.validate_proof(read(proof),common.ENV);fixed,base=prepare.fixed_inputs()
 old=A/'t1-pw2-release-preparation-v1/production_common.py';assert sha(old)=='5c155b0f9d060f18e46765489f6c0d198793a9f6cd5627f5f0e302e4e15b358f'
 tree=ast.parse(old.read_text());node=next(n for n in tree.body if isinstance(n,ast.Assign)and any(isinstance(v,ast.Name)and v.id=='ENV'for v in n.targets))
 old_env=ast.literal_eval(node.value);assert dict(old_env,**hp.HC_ENV_DELTA)==common.ENV
 source=read(A/'t1-hc-profile-feedback-heldout-v1-raw/run/01-N1/server-source.json')
 env=dict(source['runtime_flags']);assert env.pop('STRATA_DECODE_TIMING')=='1';assert env==common.ENV
 args=list(source['native_args']);profile=args.index('--expert-profile')+1
 assert args[profile]=='/t1profiles/old.bin';args[profile]=hp.QUALIFIED_NATIVE_ARGS[profile]
 assert args==hp.QUALIFIED_NATIVE_ARGS
 assert source['actual_profile_sha256']=='7f2f9d765097d6e9f031f4ae013386515e073e21db7e10313c73c29857b7daf7'
 assert hp.ALL_LIBRARIES['libstrata_prefill.a']=='5cfb2a4faa8ee7b70b8e175dabc1c5c0cb32b29863b0ee5b17cbb9d85d87e3af'
 assert [k for k in hp.ALL_LIBRARIES if hp.ALL_LIBRARIES[k]!=hp.BASE_ALL_LIBRARIES[k]]==['libstrata_prefill.a']
 report=dict(status='ROOT_T1_HC_RELEASE_TOOLING_SOURCE_AND_POLICY_REVIEW_PASS',
  draft_manifest_sha256=sha(D/'draft-manifest.json'),source_files=manifest['files'],host_review_sha256=sha(host),
  root_qualification_sha256=sha(proof),actual_HTTP_native_args_and_control_environment_replayed=True,
  production_env_delta=hp.HC_ENV_DELTA,default_feature_OFF=True,old_profile_retained=True,
  selected_rollback='stock T1R1 9b506394 /404b',canonical_build_donor='I15 ef72/de30; never implicit recovery',
  source_commit_must_be_explicit_published_origin_main=True,canonical_paths_modes_bytes_complete=True,
  dirty_worktree_not_used_by_source_preparer=True,all_nine_archives_and_N4_object_byte_identity_required=True,
  exclusive_coordination_required=True,no_CPU_build_during_GPU_lease=True,no_GPU_devices_in_build=True,
  production_prepare_separate_from_selection=True,owned_cleanup_and_actual_identity_authentication_verified_in_source=True,
  original_ABBA_counter_FAIL_and_P1_quality_FAIL_preserved=True,source_bounds_MiB={'ordinary_packet_member':32,'source_diff':256},
  large_curated_blob_pins=hp.CURATED_SOURCE_PINS,source_archive_frozen=False,canonical_build_started=False,production_promoted=False,
  no_remote_model_build_Docker_GPU_or_production_action_by_this_review=True)
 out=A/'t1-hc-release-preparation-v1-root-tooling-review.json'
 with out.open('x')as f:json.dump(report,f,indent=2);f.write('\n')
 print(json.dumps(dict(status=report['status'],output=str(out),sha256=sha(out))))
if __name__=='__main__':main()
