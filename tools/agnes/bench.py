"""A bounded native client: unchanged target draws, full assistant generation.

Run only as a guard-owned native job. No network, model scans or client traces.
"""
import argparse
import json
from pathlib import Path
import os
import random
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from serve.agnes.chat import Chat, Output


MAX=128000
V=248320


def require(test,msg):
    if not test: raise RuntimeError(msg)


def question(keys):
    return ('Look up the crate labels for these three depots: '+', '.join(keys)+'. '
            'Return only a JSON object mapping each requested depot number (as a string) to its exact label. '
            'Do not include units, markdown, or extra fields.')


def inventory(chat):
    rng=random.Random(13790)
    record=lambda key,label:f'Depot {key}, crate label: {label}. Status: verified.\n'
    values=set()
    def label():
        while True:
            value=''.join(rng.choices('ABCDEFGHJKLMNPRSTUVWXYZ',k=5))+str(rng.randint(100,999))
            if value not in values:
                values.add(value)
                return value
    keys=rng.sample(range(10000,99999),8000)
    rows=[record(key,label()) for key in keys]
    text=''.join(rows)
    n=len(chat.tok.encode(text,add_special_tokens=False).ids)
    count=round(len(rows)*114000/n)
    require(count<len(rows),'short inventory')
    requests=[[count*i//100 for i in arm] for arm in [[4,48,93],[14,55,80]]]
    truth=[{str(keys[i]):rows[i].split('label: ')[1].split('.')[0] for i in arm} for arm in requests]
    prefix='The inventory is authoritative. Each depot occurs exactly once.\n'
    msg=dict(role='user',content=prefix+''.join(rows[:count])+'\n'+question(list(truth[0])))
    ids=chat.prepare(dict(messages=[msg],reasoning_effort='xhigh',seed=906,max_tokens=8192),MAX,7).ids
    require(110000<len(ids)<116000,'retrieval budget')
    positions=[]
    for arm in requests:
        starts=[]
        for i in arm:
            needle=chat.tok.encode(rows[i],add_special_tokens=False).ids[:-1]
            j=next(j for j,t in enumerate(ids) if t==needle[0] and ids[j:j+len(needle)]==needle)
            starts.append(j)
        positions.append(starts)
    return [msg],truth,positions


class Native:
    def __init__(self,a):
        self.out=a.out
        self.batch=a.batch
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
        import numpy as np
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
        def nucleus(logp):
            # Effective OpenCode law: top-k then top-p with temperature 1.
            # Do not let the 231 vocabulary padding rows become candidates.
            scores=-logp[:248089]
            cut=np.partition(scores,19)[19]
            indices=np.flatnonzero(scores<=cut)
            ids=indices[np.argsort(scores[indices],kind='stable')[:20]]
            prob=np.exp(logp[ids]-logp[ids[0]])
            cdf=prob.cumsum()
            n=1+int(np.searchsorted(cdf,float(np.float32(.95))*cdf[-1]))
            return dict(zip(ids,prob[:n]/cdf[n-1]))
        keys=['KL','top1','NLL_reference','NLL_native','delta_NLL','sampling_tv']
        stats=[]
        for case in meta['sequences']:
            if not case['positions']: continue
            first=len(stats)
            for p in case['positions']:
                i=len(stats); y=case['ids'][p+1]
                a,b=logprob(ref[i]),logprob(test[i])
                left,right=nucleus(a),nucleus(b)
                tv=1.-sum(min(x,right.get(k,0.)) for k,x in left.items())
                stats.append([np.sum(np.exp(a)*(a-b)),a.argmax()==b.argmax(),-a[y],-b[y],a[y]-b[y],max(0.,tv)])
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

    def sparse(self):
        import numpy as np
        # Cross the first top-512 eviction and the first multi-tile
        # histogram. Require bitwise vocabulary parity, not merely argmax.
        text=self.chat.tok.encode((ROOT/'tools/agentops/harness.py').read_text(),add_special_tokens=False).ids
        for length,cuts in [(2063,[256,1]),(16513,[256,80])]:
            ids=(text*(length//len(text)+1))[:length]
            pivot=2048 if length<4096 else 16384
            rows=[pivot+i for i in (-5,-1,0,2,3,7,10)]+[length-1]
            ref=None
            for tile in cuts:
                self.send('TILE',tile)
                require(self.read()==['TILE'],'tile')
                self.send('L',len(ids),len(rows),*ids,*rows)
                require(self.read()==['L',str(len(rows))],'sparse rows')
                result=self.p.stdout.read(4*V*len(rows))
                require(len(result)==4*V*len(rows) and np.isfinite(np.frombuffer(result,'<f4')).all(),
                        'sparse finite')
                if ref is None: ref=result
                else: require(ref==result,'sparse width-dependent logits')
            self.record(sparse_logits=length,positions=rows,tiles=cuts,exact=True)

        self.send('TILE',self.batch)
        require(self.read()==['TILE'],'restore tile')

    def check(self):
        self.send("PROOF")
        require(self.read()==["PROOF","9"],"committed state comparison")
        self.record(rollback_prefixes=9,logit_widths=8,schedules=['grouped','handoff'])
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

    def retrieve(self,draft):
        # A functional sparse-attention check, distinct from the fixed-length
        # latency workload. Three labels at well-separated token positions,
        # an unchanged prefix, and a second turn querying *different* rows.
        messages,expected,positions=inventory(self.chat)
        self.reset()
        for turn,truth in enumerate(expected):
            keys=list(truth)
            if turn:
                messages.append(dict(role='user',content=question(keys)))
            prompt=self.chat.prepare(dict(messages=messages,reasoning_effort='xhigh',
                                          max_tokens=8192,seed=906+turn),MAX,draft)
            limit=min(8192,MAX-len(prompt.ids))
            result,reuse=self.generate('retrieve/'+str(turn),prompt.ids,draft,limit,seed=906+turn)
            out=Output(self.chat.tok,prompt)
            pieces=[delta for token in result for delta in out.feed(token)]+list(out.finish())
            content=''.join(d.get('content','') for d in pieces)
            reasoning=''.join(d.get('reasoning_content','') for d in pieces)
            messages.append(dict(role='assistant',content=content,reasoning_content=reasoning))
            try: answer=json.loads(content.strip())
            except (RecursionError,ValueError): answer=None
            self.record(retrieval=turn,positions=positions[turn],matched=sum(v in content for v in truth.values()),
                        strict=out.done and answer==truth,reused=reuse,reasoning=out.reasoning_tokens,
                        rows=len(prompt.ids),completion=len(result))
            if turn==0 and (not out.done or len(prompt.ids)+len(result)+9000>MAX): break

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
    p.add_argument('--retrieve',action='store_true')
    p.add_argument('--sparse',action='store_true')
    p.add_argument('--profile',action='store_true')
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
        if a.check: job.check()
        if a.profile: job.profile()
        for n in a.length: job.length(n,a.generate,a.drafts)
        if a.retrieve: job.retrieve(a.drafts[-1])
    finally: job.close()

if __name__=='__main__': main()
