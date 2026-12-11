#!/usr/bin/env python3
"""Read-only NC replay of the actual HC R2 binding, cold coding prompts and inherited protocol."""
from pathlib import Path
import ast,json,os,subprocess,sys
import runtime as rc,checks,fixture_checks,protocol,helpers as h
D=Path(__file__).resolve().parent
def read(p):return json.loads(Path(p).read_text())
def main(A):
 assert not sys.flags.optimize and not os.environ.get('PYTHONOPTIMIZE')
 m=rc.frozen();actual={str(p.relative_to(D))for p in D.rglob('*')if p.is_file()}
 assert actual==set(m['files'])|{'manifest.json'}
 for p in D.rglob('*.py'):ast.parse(p.read_bytes(),filename=str(p.relative_to(D)))
 for n in('lease.sh','run-job.sh'):subprocess.run(['sh','-n',str(D/n)],check=True)
 metadata=rc.metadata();fixture=fixture_checks.fixture_metadata(D);ledger=checks.cache_layout(D)
 km=read(D/'lease-binding/kit-manifest.json');pins=rc.PINS
 assert h.sha(D/'lease-binding/kit-manifest.json')=='b64617dc25d1420e6312501527c8c57f600d089af379b355e13eeca50ad55430'
 assert km['schema']=='selected-T1-HC-lease-kit-v1'and km['frozen']and len(km['files'])==4
 for n,pin in km['files'].items():assert h.sha(D/n)==pin,n
 assert h.sha(D/'t1-lease-pins.json')=='2c0afd7213dc70db69b2b4be49685f399d707359474bf8f34d85b72b6d26d7c0'
 assert pins['schema']=='actual-selected-stock-t1-hc-lease-v1'and not pins['automatic_I15_fallback']and not pins['automatic_previous_baseline_fallback']
 assert pins['deployed_sha256']=='91b99160738ea67b19c350dd47c896688df04149a6f9dfd3b04b9964dd8168b0'
 selection=read(D/'selection-required.json');binding=selection['actual_binding'];policy=read(D/'desired-policy.json')
 assert selection['status']=='ROOT_ACTUAL_SELECTED_R2_BOUND'and not selection['automatic_latest_selection']and not selection['R1_or_I15_fallback']
 assert all(x is not None for x in binding.values())
 for k in('commit','ELF','release','config_sha256','compose_sha256','qualification_sha256'):assert binding[k]==pins['selected'][k],k
 assert binding['lease_pins_sha256']==h.sha(D/'t1-lease-pins.json')and binding['lease_kit_manifest_sha256']==h.sha(D/'lease-binding/kit-manifest.json')
 assert binding['deployed_sha256']==pins['deployed_sha256']and binding['operator_sha256']==pins['operator_sha256']
 assert binding['canonical_build_receipt_sha256']==h.sha(D/'build/build-receipt.json')and binding['canonical_source_manifest_sha256']==h.sha(D/'build/canonical-manifest.json')
 assert policy['selected_runtime_binding']==dict(commit=rc.COMMIT,ELF=rc.ELF,release=str(rc.SELECTED))
 assert policy['selected_recovery_binding']==dict(deployed_sha256=pins['deployed_sha256'],lease_pins_sha256=binding['lease_pins_sha256'],automatic_previous_baseline_fallback=False)
 cfg=read(D/'selected/config.json');assert h.sha(D/'selected/config.json')==pins['selected']['config_sha256']
 env=read(D/'env.json');assert env==dict(cfg['env'],STRATA_DECODE_TIMING='1')
 assert env['STRATA_MTP_STAGE0']==env['STRATA_KNOWN_PP4']=='0'and all(env[n]=='1'for n in rc.HC_FLAGS)
 assert not any(n in env for n in rc.FORBIDDEN)
 base=read(D/'host-fixtures/base-command.json');saved=dict(os.environ)
 try:
  os.environ.update(STRATA_IQ_MT_MIN='1',STRATA_IQ3S_MT1='1',STRATA_UD_T1_HC_N4_SHORT='0',STRATA_STATE_HASH='1',
                    STRATA_PREFILL_PIPE='768',STRATA_MTP_STAGE0='1',STRATA_KNOWN_PP4='1',ROCP_TOOL_ATTACH='1')
  command,child,proof=rc.command(base,'C0')
  assert not any(k.startswith(rc.PREFIXES)for k in child)
  flags=rc.controls(command);assert flags==proof['controlled_native_env']
  expected={k:v for k,v in env.items()if k.startswith(rc.PREFIXES)}
  assert flags==dict(expected,HIP_VISIBLE_DEVICES='0,1,2,3')and proof['HC_short']and proof['KNOWN_PP4']is False
  for key in('HF_HUB_DISABLE_TELEMETRY','DO_NOT_TRACK'):assert env[key]=='1'and key+'=1'in command
  for k,v in(('--prefill','4096'),('--spec','6'),('--mtp-max-t','2'),('--pipeline-windows','2'),('--kv','int8'),
              ('--kv-resident','32768'),('--max-context','393216'),('--layer-split','10,23,36'),('--vram-reserve-mib','1600'),
              ('--vram-reserve-later-mib','2300'),('--adapt-every','0')):
   assert command.count(k)==1 and command[command.index(k)+1]==v,k
  assert '--no-prefill-borrow'in command and not any(k in command for k in('--prefill-pipe','--no-capture','--dump-routing','--loop-adapter','--ignore-eos','--cap-add'))
 finally:os.environ.clear();os.environ.update(saved)
 expected=[('warm-C04','C04',241,1,False),('warm-PW2-C04','C04',241,32,False)]+[(f'cold-{n}-cap{cap}',str(n),n,cap,False)for n in(65536,131072,262144)for cap in(256,512)]
 assert checks.PLAN==expected and len({x[0]for x in expected})==8
 assert read(D/'plan.json')['requests']==[list(x)for x in expected]
 assert checks.OPTIONS=='seed=12345 temperature=0 penalty_last_n=128 penalty_repeat=1.08 spec_min_p=0'
 from coding_render import Renderer,ids_sha
 renderer=Renderer(D/'fixture',A/'tokenizer-i10-verified');prompts=read(D/'fixture/prompts.json');provenance=read(D/'fixture/fixture-provenance.json')
 assert renderer.encode(renderer.original)==renderer.base_ids
 rendered=[]
 for case in provenance['cases']:
  req=read(D/'fixture'/case['request_file']);ids=renderer.encode(req)
  assert ids==prompts[str(case['n'])]['ids']and len(ids)==case['n']and ids_sha(ids)==case['ids_sha256']
  assert ids[case['task_start']:]==renderer.base_ids and 0<case['first_turn']<2048
  rendered.append(dict(n=case['n'],ids_sha256=ids_sha(ids),first_turn=case['first_turn'],task_suffix_241_exact=True))
 # Replay the existing natural protocol, including cap1 and PW2; no model is started.
 raw=A/'t1-pw2-default-profile-v2-raw/run/00-CLEAN'
 lines=h.records(raw/'protocol.jsonl');rows=h.records(raw/'requests.jsonl');log=(raw/'engine.log').read_text();prior=[]
 for tag in('warm-I06','warm-PW2-C04','after-C04-512'):
  r=next(x for x in rows if x['tag']==tag)
  it=iter((x['received_monotonic'],x['line'].split())for x in lines if x.get('tag')==tag and x['line']is not None)
  result=protocol.receive(lambda:next(it),r['n'],r['cap'])
  assert all(result[k]==r[k]for k in result if k not in('first_monotonic','last_monotonic','done_monotonic'))
  assert checks.dispatch(checks.section(log,tag),tag=='after-C04-512')['windows']>0
  assert r['pp_progress']==checks.expected_PP(r['n']);prior.append(tag)
 src=ast.parse((D/'wire.py').read_text());old=ast.parse((A/'t1-known-pp4-native-abba-v3/wire.py').read_text())
 fn=lambda tree,name:ast.dump(next(x for x in tree.body if isinstance(x,ast.FunctionDef)and x.name==name),include_attributes=False)
 assert fn(src,'identity')==fn(old,'identity')
 assert "send('QUIT');assert p.wait(timeout=300)==0"in(D/'wire.py').read_text()
 return dict(status='NC_SELECTED_HC_R2_C04_LONGCONTEXT_FROZEN_HOST_PASS',metadata=metadata,fixture=fixture,cache_layout=ledger,
  full_prompt_reencode=rendered,explicit_actual_R2_binding_only=True,selected_R2_lease_kit_byte_exact=True,
  requests=8,warmups=2,measured_cold_requests=6,one_fresh_engine=True,all_ckpt0=True,automatic_root_checkpoint_below2048=True,
  native_env_exact_selected_plus_DECODE_TIMING=True,native_command_full_env_scrub_poison_checked=True,
  historical_native_protocol_replayed=prior,identity_function_AST_same=True,natural_EOS_preserved=True,cross_cap_equality_gate=False,
  original_task_and_241_token_suffix_exact=True,original_golden_tests_and_budgets_unchanged=True,AgentOps_tests_pass_claim=False,
  sustained_output_before_measurement_claim=False,VRAM_boundary_not_peak=True,GPU_MI50_HTTP_engine_build_lease_Docker_or_tool_calls_started=False)
if __name__=='__main__':print(json.dumps(main(Path(sys.argv[1])),indent=2))

