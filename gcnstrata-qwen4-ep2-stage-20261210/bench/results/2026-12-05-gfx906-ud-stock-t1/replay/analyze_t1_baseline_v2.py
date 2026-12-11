#!/usr/bin/env python3
"""Independent raw-wire reconstruction of the first full-target stock T1 control."""
from pathlib import Path
import hashlib,json,math,re
A=Path(__import__('os').environ.get('GCNSTRATA_T1_ARTIFACTS',Path(__file__).resolve().parent));D=A/'t1-stock-i15-baseline-v2-raw';H=D/'harness';R=D/'run';O=R/'00-T1'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text())
def records(p):return [json.loads(x)for x in Path(p).read_text().splitlines()if x]
assert all((H/n).read_text().strip()=='0'for n in('job.exit','lease.exit'))
for n,h in read(H/'manifest.json')['files'].items():assert sha(H/n)==h,n
identity=read(H/'lease-restored-identity.json');assert identity['status']=='ACTUAL_SELECTED_NATIVE_AND_PYTHON_IDENTITY_PASS'
elf='de30a73de65a63ce95aed598be750fa5615fc843cd36937e3f8d083eb8494e1a'
assert read(O/'identity.json')['elf']==identity['actual_elf']==elf
cfg=read(O/'configuration.json');flags=cfg['flags'];assert flags['STRATA_ROUTE_TAIL_SKIP']=='0'
assert not any(k.startswith('STRATA_LOOP_')and k!='STRATA_LOOP_CPU_ROLE_VIEW_IQ'for k in flags)
command=read(O/'command.json');assert '--loop-adapter'not in command and command[command.index('--suffix-draft')+1]=='0'
info=read(O/'info.json');assert info['prefill_cap']=='4096'and info['prefill_stages']=='4'and info['lookup']=='0'and 'loop_passes'not in info
rows=records(O/'requests.jsonl');assert len(rows)==35
wire=records(O/'protocol.jsonl');bytag={}
for x in wire:
 if x['tag']is not None:bytag.setdefault(x['tag'],[]).append(x)
derived=[]
for r in rows:
 events=bytag[r['tag']];tokens=[int(x['line'].split()[1])for x in events if x['line'].startswith('T ')]
 done=[x for x in events if x['line'].startswith('DONE ')];assert len(done)==1;f=done[0]['line'].split()
 assert len(f)==18 and tokens==r['tokens']and len(tokens)==int(f[1])and r['n']==int(f[2])
 assert float(f[3])==r['pp_ms']and float(f[4])==r['tg_ms']and f[5]==r['finish']
 assert (int(f[6]),int(f[7]),int(f[8]),int(f[14]))==(r['accepted'],r['offered'],r['resume'],r['read_n'])
 first=next((x['t']for x in events if x['line'].startswith('T ')),None)
 post_ms=(done[0]['t']-first)*1000 if first is not None else None
 assert post_ms is None or abs(post_ms-(r['wall_ms']-r['ttft_ms']))<1e-6
 derived.append(dict(tag=r['tag'],prompt_tokens=r['n'],generated=len(tokens),finish=r['finish'],reused=r['resume'],prompt_read=r['read_n'],pp_ms=r['pp_ms'],tg_ms=r['tg_ms'],ttft_ms=r['ttft_ms'],wall_ms=r['wall_ms'],accepted=r['accepted'],offered=r['offered'],native_pp_tps=1000*r['read_n']/r['pp_ms']if r['pp_ms']else None,native_tg_tps=1000*len(tokens)/r['tg_ms']if r['tg_ms']else None,wire_post_first_tps=1000*(len(tokens)-1)/post_ms if len(tokens)>1 and post_ms else None))
selected={r['tag']:r for r in rows};semantic=[]
for tag in ['cold-65536','cold-131072','cold-262144']+[f'append-{n}'for n in(32,97,141,405,512,4096)]+['remount-target']:
 r=selected[tag];text=r['text'];body=text.removesuffix('<|im_end|>').strip();actual=json.loads(body)
 expected={'revision':5,'route':'violet-delta','quota':7391}if tag.startswith('cold-')else{'route':'cedar-north','quota':1847}
 assert actual==expected,tag;semantic.append(dict(tag=tag,expected=expected,actual=actual,passed=True))
for n in(32,97,141,405,512,4096):assert selected[f'append-{n}']['resume']==10240-n
assert selected['stop-decode']['finish']=='cancel'and 16<=len(selected['stop-decode']['tokens'])<=18
assert selected['after-stop-C04']['tokens']==selected['coding-C04-512']['tokens'][:256]
log=(O/'engine.log').read_text();slots=list(map(int,re.findall(r'expert cache ([0-9]+) slots',log)))
assert slots==[4271,4097,4172,3626]and sum(slots)==int(info['expert_slots'])==16166
assert 'STRATA_ROUTE_TAIL_SKIP=7 is ON'not in log
mem=records(O/'resources.jsonl');bounds={}
for card in('card1','card2','card3','card4'):
 values=[(x['gpus'][card]['mem_info_vram_total']-x['gpus'][card]['mem_info_vram_used'])/1048576 for x in mem]
 bounds[card]=dict(ready_free_mib=values[0],minimum_sampled_free_mib=min(values),maximum_sampled_free_mib=max(values),sample_count=len(values),transient_peak_measured=False)
out=dict(status='ROOT_T1_BASELINE_RAW_REPLAY_PASS',elf=elf,requests=35,semantic_checks=semantic,actual_max_context=262144,configured_context=393216,resident_KV=32768,slots=slots,static_T2_profile_temporary=True,rows=derived,boundary_VRAM=bounds,stop_decode_and_after_stop_prefix_exact=True,remount_test=dict(observed_reuse=selected['remount-target']['resume'],valid_cache_remount_proved=False,reason='ckpt=0 live append consumes the only retained live prefix; this request is a cold semantic check, not remount proof. A dedicated ckpt=1 park/remount sequence remains required.'),metric_correction='Ordinary DONE TG starts before its first verify window; frozen tg_postfirst_tps=(n-1)/TG is not post-first timing. This independent report uses native n/TG and reconstructs first-ID-to-DONE from raw wire timestamps.',sustained_long_decode_measured=False,state_hash_qualified=False,AgentOps_qualified=False,production_promoted=False,restored_I15=True,archive_sha256=read(A/'t1-stock-i15-baseline-v2-archive-receipt.json')['sha256'])
(A/'t1-stock-i15-baseline-v2-root-analysis.json').write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps({k:v for k,v in out.items()if k not in('rows','semantic_checks')},indent=2))
for r in derived:
 if r['tag'].startswith(('coding-','cold-','append-'))and'detour'not in r['tag']:print(json.dumps(r))
