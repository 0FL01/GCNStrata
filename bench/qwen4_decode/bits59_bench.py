"""Bits59 lab driver: one cold process per routed-weight variant, the same 18
development excerpts (128:641) per process, final residual dump only."""
import sys,os,uuid,time,json,hashlib,glob
from pathlib import Path
os.umask(0o077)
D=Path.cwd();H=Path.home();R=H/'strata-rd';N=D.parent
sys.path[:0]=[str(D/'source/bench/qwen4_decode'),str(R/'warm-oracle')]
import profile_native as profile,warm_oracle as w
q=profile.q
def check(p,h):assert hashlib.file_digest(open(p,'rb'),'sha256').hexdigest()==h,str(p)
C=H/'strata/configs/swift-qwen4-35b-a3b-q8-orca3-vision-cache6-20261214-eos-v2.json';check(C,'f71e147997bdbae6f48a83e21264b4d1dc9d7902bff973b857e81ef13b7725c3');cfg=w.load(C);profile.validate_cache_policy(cfg['args'],True);env=cfg['env'];profile.clean_profile_environment(env)
assert cfg['vision']['gpu']==False and cfg['vision']['elastic']==False and '--vision' in cfg['args'] and env['STRATA_Q8_DIRECT512']==env['STRATA_Q4_SAMPLE_TP4']=='1'
assert not any('SECRET' in k or 'API_KEY' in k for k in env) and 'STRATA_BITS59' not in env
mounts=sorted({Path(x).parent for x in cfg['args']+list(env.values()) if x.startswith('/')});assert all(m.is_dir() and len(m.parts)>=5 for m in mounts)
files=sorted(glob.glob('../read29/set1/*/*.ids'))+sorted(glob.glob('../draw27/all5/0trace/*.ids'))
assert len(files)==18
fixtures=[json.load(open(f))[128:641] for f in files]
assert len(set(tuple(x) for x in fixtures))==18 and all(len(x)==513 for x in fixtures)
pin=(D/'pin').read_text().split()[0]
root=sys.argv[1];modes=sys.argv[2:];assert root.isalnum() and modes
assert all(m in ('none','g32','w8','w6','w4','a32') for m in modes)
out=D/root;out.mkdir();results=[]
f=D/'build/strata';check(f,pin)
print('ready',len(fixtures),modes,pin)
for j,mode in enumerate(modes):
 w.gpu_guard(9);assert os.path.samefile('/proc/self/fd/8',H/'gpu.lock')
 ex=dict(STRATA_SWIFT_TOPK_LONG='1',STRATA_QSA_OCTET='1',STRATA_PREFILL_DUMP_R_ALL='/o/final')
 if mode!='none':ex['STRATA_BITS59']=mode
 d=out/(str(j)+mode);d.mkdir();owner=uuid.uuid4().hex;name='bits59-'+owner[:16]
 cmd=['docker','run','--rm','--init','-i','--name',name,'--label','qwen4.prefill.frontier=owned','--label','qwen4.qualification.owner='+owner,'--pull','never','--network','none','--device=/dev/kfd','--device=/dev/dri','--group-add=video','--ipc=host','--ulimit','memlock=-1:-1','-v',f'{f}:/qualified-strata:ro']
 for m in mounts:cmd+=['-v',f'{m}:{m}:ro']
 cmd+=['-v',f'{d}:/o:rw']
 for k,v in sorted({**env,**ex}.items()):cmd+=['-e',k+'='+v]
 cmd+=['--entrypoint','/qualified-strata',w.IMAGE,'--serve',*cfg['args']]
 print(mode,'starting',flush=True);t0=time.monotonic();native=q.Native(cmd,name,owner,d/'native.private.log',1200);ok=False;stride=None
 try:
  native.ready(300);print(mode,'ready',round(time.monotonic()-t0,1),flush=True)
  for k,ids in enumerate(fixtures):
   case=f'x{k}';line=q.native_request_line(ids,2,1,None);old='temperature=0 top_k=1 top_p=1 seed=1234';assert old in line;line=line.replace(old,'temperature=1 top_k=20 top_p=0.95 seed=42')
   until=time.monotonic()+360
   def take():return native.take(until)
   native.send(line);r=q.receive(take,native.send,ids,2,case,False,started=time.monotonic_ns())
   assert r['finish'] in ('stop','length') and r['reused']==0,(r['finish'],r['reused'])
   size=(d/'final').stat().st_size
   if stride is None:stride=size;assert 480*16384<=stride<=513*16384,stride
   assert size==stride*(k+1),size
   results.append(dict(mode=mode,case=case,generated=r['generated'],pp_ms=r['pp_ms'],input_sha256=r['input_sha256'],output_sha256=r['output_sha256']))
   q.dump(out/'summary.json',results)
   print(mode,case,r['generated'],r['finish'],round(r['pp_ms'],1),r['output_sha256'][:12],flush=True)
  ok=True
 finally:
  try:native.close(ok)
  finally:native.p.stdin.close()
