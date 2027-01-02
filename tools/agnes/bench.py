"""A bounded native client: unchanged target draws, full assistant generation.

Run only as a guard-owned native job. No network, model scans or client traces.
"""
import argparse
import json
from pathlib import Path
import os
import subprocess
import sys
import time
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from serve.agnes.chat import Chat


MAX=128000
V=248320


def require(test,msg):
    if not test: raise RuntimeError(msg)


class Native:
    def __init__(self,a):
        self.out=a.out
        self.chat=Chat(a.weights)
        self.log=self.out.with_suffix('.log').open('x')
        self.p=subprocess.Popen([a.engine,'--weights',a.weights,'--ctx','500000','--draft','7',
                                 '--diagnostics','--batch',str(a.batch)],stdin=subprocess.PIPE,
                                stdout=subprocess.PIPE,stderr=self.log)
        require(self.read()==['READY'],'engine startup failed')
        self.proc=Path('/proc')/str(self.p.pid)
        self.majflt=self.faults()
        self.memory('ready')

    def faults(self):
        return int((self.proc/'stat').read_text().rsplit(')',1)[1].split()[9])

    def memory(self,label):
        vram={}
        for path in sorted(Path('/sys/class/drm').glob('card*/device/mem_info_vram_used')):
            vram[path.parent.resolve().name]=int(path.read_text())
        host={}
        for row in (self.proc/'status').read_text().splitlines():
            name,t=row.split(':',1)
            if name in ('VmLck','VmRSS','VmSwap','VmHWM'): host[name]=int(t.split()[0])
        self.record(memory=label,device_used=vram,host_kib=host,post_ready_majflt=self.faults()-self.majflt)

    def read(self):
        row=self.p.stdout.readline().decode().strip().split()
        require(row and row[0]!='E','native failure')
        return row

    def send(self,*items):
        self.p.stdin.write((' '.join(map(str,items))+'\n').encode())
        self.p.stdin.flush()

    def reset(self):
        self.send('RESET')
        require(self.read()==['RESET'],'reset failed')

    def record(self,**receipt):
        line=json.dumps(receipt,allow_nan=False)
        print(line,flush=True)
        with self.out.open('a') as f: print(line,file=f)

    def generate(self,name,ids,draft,n,seed=8539,stop=0):
        require(0<len(ids)<=MAX-n,'context cap')
        tic=time.perf_counter()
        s=self.chat.sampling
        self.send('G',n,seed,s['temperature'],s['top_k'],s['top_p'],draft,len(ids),*ids)
        result=[]; start=None; fresh=reuse=0
        while True:
            row=self.read()
            if row[0]=='P': reuse,fresh=map(int,row[1:]);continue
            if row[0]=='D': break
            require(row[0]=='T','unexpected record')
            if start is None: start=time.perf_counter()
            result.append(int(row[1]))
            if stop and len(result)==stop: self.send('STOP')
        elapsed=time.perf_counter()-tic
        count,acc,attempt=map(int,row[1:4]); pp,decode=map(float,row[4:])
        require(0<count==len(result)<=n and fresh+reuse==len(ids) and 0<=acc<=attempt,'native accounting')
        self.efficiency=acc,attempt
        self.record(request=name,prompt=len(ids),cache=reuse,fresh=fresh,generated=count,seed=seed,
                    draft=draft,**s,**self.chat.neutral,accepted=acc,offered=attempt,
                    acceptance=acc/attempt if attempt else None,pp_s=pp,tg_s=decode,
                    pp_tps=fresh/pp if pp else None,tg_tps=(count-1)/decode if count>1 else None,
                    ttft_s=start-tic,elapsed_s=elapsed,stopped=bool(stop),eos=result[-1] in (248044,248046))
        if name.startswith('length') or name=='recovery': self.memory(name+'/d'+str(draft))
        return result,reuse

    def compare(self,ref,actual,name):
        if actual!=ref:
            at=next((i for i,(x,y) in enumerate(zip(ref,actual)) if x!=y),min(len(ref),len(actual)))
            raise RuntimeError(f'{name} diverged at {at}: {ref[at:at+3]} vs {actual[at:at+3]}')
        self.record(match=name,ids=len(ref))

    def logits(self,reference):
        meta=json.loads((reference/'oracle.json').read_text())
        native=self.out.with_suffix('.f32')
        with native.open('xb') as f:
            for case in meta['sequences']:
                rows=case['positions']
                if case['split']!='heldout': continue
                ids=case['ids']
                require(0<len(ids)<=MAX,'context cap')
                self.send('L',len(ids),len(rows),*ids,*rows)
                require(self.read()==['L',str(len(rows))],'logits header')
                payload=self.p.stdout.read(4*len(rows)*V)
                require(len(payload)==4*len(rows)*V,'short logits')
                f.write(payload)
        ref=np.memmap(reference/'oracle.f32',dtype='<f4',mode='r').reshape(-1,V)
        test=np.memmap(native,dtype='<f4',mode='r').reshape(-1,V)
        require(test.shape==ref.shape,'logit shape')
        def logprob(z):
            z=z.astype('f8')-float(z.max())
            return z-np.log(np.exp(z).sum())
        keys=['KL','top1','NLL_reference','NLL_native','delta_NLL']
        stats=[]
        for case in meta['sequences']:
            if not case['positions']: continue
            first=len(stats)
            for p in case['positions']:
                i=len(stats); y=case['ids'][p+1]
                a,b=logprob(ref[i]),logprob(test[i])
                stats.append([np.sum(np.exp(a)*(a-b)),a.argmax()==b.argmax(),-a[y],-b[y],a[y]-b[y]])
            self.record(category=case['category'],case=case.get('name'),rows=len(stats)-first,**dict(zip(keys,np.mean(stats[first:],axis=0))))
        require(len(stats)==len(ref),'reference row count')
        self.record(category='all',rows=len(stats),KL_median=float(np.median(np.asarray(stats)[:,0])),
                    KL_p95=float(np.percentile(np.asarray(stats)[:,0],95)),**dict(zip(keys,np.mean(stats,axis=0))))

    def prompt(self,text):
        return self.chat.prepare(dict(messages=[dict(role='user',content=text)],reasoning_effort='xhigh'),MAX,7).ids

    def profile(self):
        for w in [1,4,8,128,256]: self.profile_one(w)

    def profile_one(self,w):
        fields=['attn_hc','attention','mlp_hc','routing','experts','shared']
        self.send('PROFILE',w,4 if w>=128 else 16)
        for block in (2,3):
            a=self.read()
            require(a[:3]==['PROFILE',str(block),str(w)] and len(a)==9,'profile')
            self.record(block=block,rows=w,phase_us=dict(zip(fields,map(float,a[3:]))))

    def variants(self):
        self.send('OPTIONS',256,0,0,0,0)
        require(self.read()==['OPTIONS'],'variants control')
        prompt=self.prompt('How would you implement a robust async test runner with dependency tracking and deterministic result order? Give Python code.')
        baseline,_=self.generate('control',prompt,0,160)
        for shift,reg,shared in [(0,0,0),(0,5,0),(-1,0,0),(1,0,0),(0,1,0),(0,2,0),(0,3,0),(0,0,1)]:
            self.send('OPTIONS',256,shift,reg,shared,0)
            require(self.read()==['OPTIONS'],'options')
            name=f'tap{shift:+d}/reg{reg}/shared{shared}'
            result,_=self.generate(name,prompt,7,160)
            self.compare(baseline,result,name)
        for split in (2,4):
            self.send('OPTIONS',256,0,0,0,split)
            require(self.read()==['OPTIONS'],'options')
            result,_=self.generate(f'pair{split}',prompt,7,160)
            self.compare(baseline,result,f'pair{split}')
        self.send('OPTIONS',256,0,0,0,0)
        require(self.read()==['OPTIONS'],'options')

    def waves(self):
        self.send('OPTIONS',256,0,0,0,0)
        require(self.read()==['OPTIONS'],'waves control')
        ids=self.prompt('How would you implement a robust async test runner with dependency tracking and deterministic result order? Give Python code.')
        baseline,_=self.generate('control',ids,0,160)
        for k,cut in [(7,4),(7,5),(7,6),(7,7),(3,6),(3,7),(5,7)]:
            self.send('OPTIONS',256,0,0,0,cut)
            require(self.read()==['OPTIONS'],'options')
            name=f'wave{cut-4}/k{k}' if cut>4 else f'pair{cut}'
            result,_=self.generate(name,ids,k,160)
            self.compare(baseline,result,name)

    def coupled(self):
        prompt=self.prompt('Explain how to implement a cancellable hierarchical timer wheel. Show executable Python, tests and complexity. Discuss races around reset and cancellation.')
        ids=self.chat.tok.encode((ROOT/'tools/agentops/harness.py').read_text(),add_special_tokens=False).ids[:4096-len(prompt)]+prompt
        for seed in [8539,20270103]:
            for shared in (0,1,2):
                self.send('OPTIONS',256,0,0,shared,7)
                require(self.read()==['OPTIONS'],'options')
                if shared!=1:
                    ref,_=self.generate('race/ar' if shared else 'cdf/ar',ids,0,320,seed=seed)
                for k in (3,7):
                    label=['greedy','cdf','race'][shared]
                    seq,_=self.generate(label,ids,k,320,seed=seed)
                    self.compare(ref,seq,label)

    def prefill(self):
        prompt=self.prompt('Explain how to implement a cancellable hierarchical timer wheel. Show executable Python, tests and complexity. Discuss races around reset and cancellation.')
        body=self.chat.tok.encode((ROOT/'tools/agentops/harness.py').read_text(),add_special_tokens=False).ids
        for length,tiles in [(96,[256,48,32,16,-32,-16]),(len(prompt),[256,128,96,80,64,48,32,-64,-48,-32]),
                             (1024,[256,128,96,80,64,-256,-128,-80]),(4096,[256,224,192,128,80,-128,-192,-256])]:
            ids=(body+prompt)[-length:]
            ref=None
            for tile in tiles:
                self.send('OPTIONS',tile,0,0,0,7)
                require(self.read()==['OPTIONS'],'options')
                label=f'pp{length}/tile{tile}'
                seq,_=self.generate(label,ids,7,5)
                if ref is None: ref=seq
                else: self.compare(ref,seq,label)

    def fan(self):
        ids=self.prompt('Explain how to implement a cancellable hierarchical timer wheel. Show executable Python, tests and complexity. Discuss races around reset and cancellation.')
        ref=None
        for mode in [0,6,7,7,6,0]:
            self.send('OPTIONS',256,0,mode,0,7)
            require(self.read()==['OPTIONS'],'options')
            label='fan'+str(mode)
            seq,_=self.generate(label,ids,0,96)
            if ref is None: ref=seq
            else: self.compare(ref,seq,label)
            self.profile_one(1)

    def sparse(self):
        # Cross the first top-512 eviction and the first multi-tile
        # histogram. Require bitwise vocabulary parity, not merely argmax.
        text=self.chat.tok.encode((ROOT/'tools/agentops/harness.py').read_text(),add_special_tokens=False).ids
        for length,cuts in [(2063,[256,1]),(16513,[256,80])]:
            ids=(text*(length//len(text)+1))[:length]
            pivot=2048 if length<4096 else 16384
            rows=[pivot+i for i in (-5,-1,0,2,3,7,10)]+[length-1]
            ref=None
            for tile in cuts:
                self.send('OPTIONS',tile,0,0,0,7)
                require(self.read()==['OPTIONS'],'options')
                self.send('L',len(ids),len(rows),*ids,*rows)
                require(self.read()==['L',str(len(rows))],'sparse rows')
                result=self.p.stdout.read(4*V*len(rows))
                require(len(result)==4*V*len(rows) and np.isfinite(np.frombuffer(result,'<f4')).all(),
                        'sparse finite')
                if ref is None: ref=result
                else: require(ref==result,'sparse width-dependent logits')
            self.record(sparse_logits=length,positions=rows,tiles=cuts,exact=True)

    def kernels(self):
        ids=self.prompt('Explain how to implement a cancellable hierarchical timer wheel. Show executable Python, tests and complexity. Discuss races around reset and cancellation.')
        ref=None
        for mode in [7,8,9,10,10,9,8,7]:
            self.send('OPTIONS',256,0,mode,0,7)
            require(self.read()==['OPTIONS'],'options')
            label='kernels'+str(mode)
            seq,_=self.generate(label,ids,0,96)
            if ref is None: ref=seq
            else: self.compare(ref,seq,label)
            self.profile_one(1)
        for mode in (7,11,11,7):
            self.send('OPTIONS',256,0,mode,0,7)
            require(self.read()==['OPTIONS'],'options')
            label='selector' if mode==7 else 'unary'
            seq,_=self.generate(label,ids,7,96)
            self.compare(ref,seq,label)

    def handoff(self):
        prompt=self.prompt('Explain how to implement a cancellable hierarchical timer wheel. Show executable Python, tests and complexity. Discuss races around reset and cancellation.')
        body=self.chat.tok.encode((ROOT/'tools/agentops/harness.py').read_text(),add_special_tokens=False).ids
        for length,seed in [(4096,8539),(8192,20270103)]:
            ids=(body*10)[:length-len(prompt)]+prompt
            require(len(ids)==length,'handoff prompt')
            ref=None
            stats={}
            for k,cut in [(0,7),(7,7),(7,10),(7,10),(7,7),(1,7),(1,10),(3,10),(5,10)]:
                self.send('OPTIONS',256,0,10,0,cut)
                require(self.read()==['OPTIONS'],'options')
                label=f'drain{cut}/k{k}'
                seq,_=self.generate(label,ids,k,256,seed=seed)
                if ref is None: ref=seq
                else: self.compare(ref,seq,label)
                require(stats.setdefault(k,self.efficiency)==self.efficiency,'handoff acceptance drift')

    def check(self):
        self.send("PROOF")
        require(self.read()==["PROOF","9"],"committed state comparison")
        self.record(rollback_prefixes=9,logit_widths=8,cuts=[0,4,7,10])
        ids=self.prompt('Explain how to merge two sorted, possibly infinite Python generators. Include a working example and discuss ties.')
        ar,_=self.generate('short/ar',ids,0,96)
        for d in (7,3,1,5):
            self.reset()
            seq,_=self.generate('short/cold',ids,d,len(ar))
            self.compare(ar,seq,'AR vs draft '+str(d))
        seq,reused=self.generate('short/warm',ids,7,len(ar))
        require(reused==len(ids)-1,'exact prompt not restored')
        self.compare(ar,seq,'cached vs AR')
        nxt=ids+ar+self.chat.tok.encode('\nWhat if a third source arrives?',add_special_tokens=False).ids
        seq,reused=self.generate('branch',nxt,7,48)
        require(reused>=len(ids)-1,'prefix continuation lost')
        self.reset(); cold,_=self.generate('branch/ar',nxt,0,48)
        self.compare(cold,seq,'continued branch vs AR')
        aborted,_=self.generate('cancel',ids,7,1024,stop=8)
        require(8<=len(aborted)<len(ar),'cancel did not drain')
        again,_=self.generate('recovery',ids,7,len(ar))
        self.compare(ar,again,'cancel/recovery')

    def attention(self):
        prompt=self.prompt('Explain the invariants for a concurrent bounded work queue. How do you handle cancellation?')
        body=self.chat.tok.encode((ROOT/'tools/agentops/harness.py').read_text(),add_special_tokens=False).ids
        ids=(body*10)[:4096-len(prompt)]+prompt
        ref=None
        for mode in [0,4,4,0]:
            self.send('OPTIONS',256,0,mode,0,0)
            require(self.read()==['OPTIONS'],'options')
            seq,_=self.generate(f'QSA{6 if mode else 12}',ids,5,96)
            if ref is None: ref=seq
            else: self.compare(ref,seq,'QSA6/12')

    def length(self,count,n,drafts):
        # Same forced input, seed and output limit on both sides. No thinking
        # mode substitution, time spent and freely selected IDs are recorded.
        prefix=self.chat.tok.encode((ROOT/'tools/agentops/harness.py').read_text(),add_special_tokens=False).ids
        end=self.prompt('Analyze the trade-offs of a bounded priority work queue. Write a Python implementation with cancellation.')
        require(len(end)<count and count+n<=MAX,'length')
        ids=(prefix*(1+count//len(prefix)))[:count-len(end)]+end
        reference=None
        for d in drafts:
            self.reset()
            result,_=self.generate('length',ids,d,n)
            if reference is not None: self.compare(reference,result,'length/'+str(d))
            else: reference=result
        result,reused=self.generate('length/warm',ids,drafts[-1],n)
        require(reused==count-1,'long prefix reuse')
        self.compare(reference,result,'length/warm')

    def close(self):
        self.p.stdin.close()
        require(not self.p.wait(timeout=60),'native exit')
        self.log.close()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--weights',type=Path,default=Path('/home/radneon/models/agnes-a2'))
    p.add_argument('--engine',type=Path,default=ROOT/'native/strata-agnes')
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--reference',type=Path)
    p.add_argument('--batch',type=int,default=256)
    p.add_argument('--sparse',action='store_true')
    p.add_argument('--handoff',action='store_true')
    p.add_argument('--kernels',action='store_true')
    p.add_argument('--fan',action='store_true')
    p.add_argument('--mode',type=int,choices=range(12),default=0)
    p.add_argument('--prefill',action='store_true')
    p.add_argument('--coupled',action='store_true')
    p.add_argument('--shared',type=int,choices=range(3),default=0)
    p.add_argument('--waves',action='store_true')
    p.add_argument('--cut',type=int,choices=range(11))
    p.add_argument('--attention',action='store_true')
    p.add_argument('--profile',action='store_true')
    p.add_argument('--variants',action='store_true')
    p.add_argument('--check',action='store_true')
    p.add_argument('--length',type=int,nargs='+',default=[])
    p.add_argument('--drafts',type=int,nargs='+',default=[0,7])
    p.add_argument('--generate',type=int,default=256)
    a=p.parse_args()
    require(os.getenv('STRATA_PROGRESS') and not a.out.exists(),'lab environment and fresh path required')
    job=Native(a)
    try:
        if a.reference: job.logits(a.reference)
        if a.sparse: job.sparse()
        if a.handoff: job.handoff()
        if a.kernels: job.kernels()
        if a.fan: job.fan()
        if a.prefill: job.prefill()
        if a.coupled: job.coupled()
        if a.variants: job.variants()
        if a.waves: job.waves()
        if a.cut is not None:
            job.send('OPTIONS',256,0,a.mode,a.shared,a.cut)
            require(job.read()==['OPTIONS'],'options')
        if a.check: job.check()
        if a.profile: job.profile()
        if a.attention: job.attention()
        for n in a.length: job.length(n,a.generate,a.drafts)
    finally: job.close()

if __name__=='__main__': main()
