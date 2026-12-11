#!/usr/bin/env python3
"""Matched raw-native Qwen4 PP4 probe. Run under the identity-bound GPU lease."""
import argparse, hashlib, json, os, struct, subprocess, sys, threading, time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[3]))
from tools.strata_tokenizer import Tokenizer
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
ap=argparse.ArgumentParser()
ap.add_argument("--out",required=True); ap.add_argument("--binary",required=True)
ap.add_argument("--plan",required=True); ap.add_argument("--fixtures",required=True)
ap.add_argument("--make-fixtures",action="store_true")
a=ap.parse_args(); out=Path(a.out); out.mkdir(parents=True,exist_ok=True)
root=Path.home()/"strata"; model=Path.home()/"models-nvme/qwen4-35b-a3b-abliterated"
derived=model/"runtime-20261208"; cfgpath=root/"configs/qwen4-35b-a3b-q4km-pp4-baseline-20261208.json"
cfg=json.loads(cfgpath.read_text()); cfgsha=sha(cfgpath)
assert cfgsha=="c4a1815b745ddeab23b749d97bcb72f00a1a4c5cd3b0da38e6e153674cb78d09"
args=[x.replace("/mnt/data-hdd/models/qwen4-35b-a3b-derived-20261208",str(derived)) for x in cfg["args"]]
fp=Path(a.fixtures)
if a.make_fixtures:
 assert not fp.exists()
 tok=Tokenizer.from_dir(derived/"pack-trunk40/tokenizer")
 body=tok.encode("\n\n".join(p.read_text(errors="replace") for p in sorted(Path("docs").glob("*.md"))),parse_special=False)
 head=tok.encode("<|im_start|>user\n",parse_special=True)
 tail=tok.encode("\nSummarize the document's technical constraints and give a concise checklist.\n<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",parse_special=True)
 fixtures={}
 for n in (256,2048,8192,16384,32768,65536,131072,349000):
  ids=head+(body*((n//len(body))+1))[:n-len(head)-len(tail)]+tail
  fixtures[str(n)]={"ids":ids,"sha256":hashlib.sha256(struct.pack("<%di"%len(ids),*ids)).hexdigest()}
 fp.write_text(json.dumps(fixtures,separators=(",",":"))+"\n")
fixtures=json.loads(fp.read_text())
plan=json.loads(Path(a.plan).read_text())
meta={"binary":str(Path(a.binary).resolve()),"elf_sha256":sha(a.binary),"config_sha256":cfgsha,
      "fixtures_sha256":sha(fp),"plan":plan,"image":"sha256:bccb7ee7e7a78274519db9a43ba63c34ddd2e74bb60f8764a8f50aaee1f2c646","args":args}
(out/"identity.json").write_text(json.dumps(meta,indent=2)+"\n")
name=os.environ["QWEN4_LAB_NAME"]
for arm in plan:
 env={**cfg["env"],**arm.get("env",{}),"ROCR_VISIBLE_DEVICES":"0,1,2,3"}
 if not arm.get("diagnostic",False):
  assert not any(k in env for k in ("STRATA_PREFILL_TIMING","STRATA_STATE_HASH","ROCP_TOOL_ATTACH"))
 launchargs=list(args)
 for key,value in arm.get("args",{}).items():
  if key in launchargs: launchargs[launchargs.index(key)+1]=str(value)
  else: launchargs.extend([key,str(value)])
 cmd=["docker","run","--rm","--init","-i","--name",name,"--label","qwen4.prefill.frontier=owned",
  "--pull","never","--network","none","--device=/dev/kfd","--device=/dev/dri","--group-add=video",
  "--ipc=host","--ulimit","memlock=-1:-1",
  "-v",f"{model}:{model}:ro","-v",f"{Path(a.binary).resolve()}:/qualified-strata:ro","-v",f"{out.resolve()}:/evidence"]
 for k,v in env.items():cmd+=["-e",f"{k}={v}"]
 cmd+=["--entrypoint","/qualified-strata",meta["image"],"--serve",*launchargs]
 (out/(arm["name"]+".launch.json")).write_text(json.dumps({"env":env,"args":launchargs,"cmd":cmd},indent=2)+"\n")
 print("ARM",arm["name"],env,flush=True)
 with (out/(arm["name"]+".log")).open("w",buffering=1) as log:
  p=subprocess.Popen(cmd,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1)
  timer=threading.Timer(arm.get("timeout",600),lambda:subprocess.run(["docker","stop","-t","10",name],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL));timer.start()
  try:
   ready=False
   for line in p.stdout:
    log.write(line)
    if line.startswith("READY "): ready=True;print(arm["name"],line.strip(),flush=True);break
   if not ready:raise RuntimeError("no READY")
   for ix,case in enumerate(arm["cases"]):
    n,pipe=case["n"],case.get("pipe",512); ids=fixtures[str(n)]["ids"]
    cap=case.get("cap",32);ckpt=case.get("ckpt",0)
    log.write(f"CASE {ix} {n} pipe={pipe} cap={cap}\n")
    started=time.monotonic_ns()
    p.stdin.write(f"GEN {cap} ckpt={ckpt} pipe={pipe} "+",".join(map(str,ids))+"\n");p.stdin.flush()
    tokens=[];done=None;first=None;phase=[]
    for line in p.stdout:
     log.write(line)
     if line.startswith("T "):
      if first is None:first=time.monotonic_ns()
      tokens.append(int(line.split()[1]))
     if "strata prefill timing:" in line:phase.append(line.strip())
     if line.startswith("ERR"):raise RuntimeError(line.strip())
     if line.startswith("DONE "):done=line.strip();break
    finished=time.monotonic_ns()
    if not done:raise RuntimeError("no DONE")
    f=done.split(); pp,tg=float(f[3]),float(f[4])
    rec={"arm":arm["name"],"case":ix,"n":n,"pipe":pipe,"cap":cap,"input_sha256":fixtures[str(n)]["sha256"],
      "pp_ms":pp,"tg_ms":tg,"generated":int(f[1]),"finish":f[5],"accept":int(f[6]),"offered":int(f[7]),
      "reused":int(f[8]),"pp_tps":(int(f[2])-int(f[8]))*1000/pp if pp else 0,
      "tg_tps":int(f[1])*1000/tg if tg else 0,"wall_ms":(finished-started)/1e6,
      "first_ms":(first-started)/1e6 if first else None,"tokens":tokens,"done":done,"phases":phase}
    print(json.dumps(rec),flush=True)
    with (out/"results.jsonl").open("a") as sink:sink.write(json.dumps(rec)+"\n")
    assert len(tokens)==rec["generated"],"token accounting"
    if not case.get("allow_reuse",False):assert rec["reused"]==0,"not cold"
   p.stdin.write("QUIT\n");p.stdin.flush()
   for line in p.stdout:log.write(line)
   assert p.wait(timeout=45)==0,"native exit"
  finally:
   timer.cancel()
   if p.poll() is None:
    subprocess.run(["docker","stop","-t","10",name],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
    p.wait(timeout=30)

