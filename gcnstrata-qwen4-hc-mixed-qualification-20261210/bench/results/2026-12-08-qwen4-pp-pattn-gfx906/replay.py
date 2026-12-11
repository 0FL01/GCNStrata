import os,sys,json,time,subprocess,re,hashlib,threading,statistics
from pathlib import Path
from tools.strata_tokenizer import Tokenizer
root=Path.home()/"strata"
cfg=json.loads((root/"configs/qwen4-35b-a3b-q4km-pp4-baseline-20261208.json").read_text())
s=Path.home()/"models-nvme/qwen4-35b-a3b-abliterated"
d=s/"runtime-20261208"
old="/mnt/data-hdd/models/qwen4-35b-a3b-derived-20261208"
args=[a.replace(old,str(d)) for a in cfg["args"]]
out=Path(sys.argv[1]); tok=Tokenizer.from_dir(d/"pack-trunk40/tokenizer")
# Use the same real document body at each length. Distinct one-token headers
# prevent accidental prefix reuse; ckpt=0 disables checkpoint construction.
body=tok.encode("\n\n".join(p.read_text(errors="replace") for p in sorted(Path("docs").glob("*.md"))),parse_special=False)
tail=tok.encode("\nSummarize the document's technical constraints and give a concise checklist.\n<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",parse_special=True)
def run(arm,env_extra,cases):
 cmd=["docker","run","--rm","-i","--network","none","--device=/dev/kfd","--device=/dev/dri","--group-add=video","--ipc=host","--ulimit","memlock=-1:-1",
      "-v",f"{s}:{s}:ro","-v",f"{Path.cwd()}/build-q4lite/strata:/qualified-strata:ro"]
 env={**cfg["env"],**env_extra,"STRATA_PREFILL_TIMING":"1","ROCR_VISIBLE_DEVICES":"0,1,2,3"}
 for k,v in env.items():cmd+=["-e",f"{k}={v}"]
 cmd+=["--entrypoint","/qualified-strata","sha256:bccb7ee7e7a78274519db9a43ba63c34ddd2e74bb60f8764a8f50aaee1f2c646","--serve",*args]
 print("ARM",arm,env_extra,flush=True)
 with open(out/(arm+".log"),"w",buffering=1) as log:
  p=subprocess.Popen(cmd,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1)
  timer=threading.Timer(240,p.terminate);timer.start()
  try:
   ready=False
   for line in p.stdout:
    log.write(line)
    if line.startswith("READY "): ready=True;print(arm,line.strip(),flush=True);break
   if not ready:raise RuntimeError("engine failed before READY")
   for ix,(n,pipe) in enumerate(cases):
    head=tok.encode("<|im_start|>user\n",parse_special=True)
    ids=head+(body*((n//len(body))+1))[:n-len(head)-len(tail)]+tail
    log.write(f"CASE {ix} {n} pipe={pipe}\n")
    p.stdin.write(f"GEN 16 ckpt=0 pipe={pipe} "+",".join(map(str,ids))+"\n");p.stdin.flush()
    phases=[];tokens=[];done=None
    for line in p.stdout:
     log.write(line)
     if "strata prefill timing:" in line and "GPU timeline" in line:phases.append(line.strip())
     if line.startswith("T "):tokens.append(int(line.split()[1]))
     if line.startswith("DONE "):done=line.strip();break
     if line.startswith("ERR"):raise RuntimeError(line.strip())
    if not done:raise RuntimeError("missing DONE")
    a=done.split()
    rec={"arm":arm,"n":n,"pipe":pipe,"pp_ms":float(a[3]),"tg_ms":float(a[4]),"generated":int(a[1]),"reused":int(a[8]),"accept":int(a[6]),"offered":int(a[7]),"finish":a[5],"pp_tps":round((int(a[2])-int(a[8]))*1000/float(a[3]),1),"tokens":tokens,"phases":phases,"done":done}
    print(json.dumps(rec,ensure_ascii=False),flush=True)
    with open(out/"pattn-results.jsonl","a") as f:f.write(json.dumps(rec)+"\n")
    if rec["reused"]:raise RuntimeError("not a cold prompt")
   p.stdin.write("QUIT\n");p.stdin.flush()
   for line in p.stdout:log.write(line)
   if p.wait(timeout=20)!=0:raise RuntimeError("engine exit")
  finally:
   timer.cancel()
   if p.poll() is None:p.terminate();p.wait(timeout=20)
cases=[(8192,0),(16384,1024),(32768,512),(65536,512),(16384,1024)]
run("paired_baseline",{},cases)
run("paired_pattn",{"STRATA_PATTN_GFX906":"1"},cases)
