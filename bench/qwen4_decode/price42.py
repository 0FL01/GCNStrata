import numpy as np,json,sys,heapq
from pathlib import Path
D=Path(sys.argv[1]);seed=int(sys.argv[2]);inputs={'review':json.load(open('../field24/review.json'))}
dt=np.dtype([('pos','i8'),('anchor','i8'),('steps','i8'),('ids','i4',(7,16)),('edges','f4',(7,16,16))]);z=np.fromfile(D/'edges.bin',dt);assert np.all(z['steps']==7)
def gumbel(p,ids):
 c=p.astype(np.uint64)
 h=np.uint64(seed) ^ (c*np.uint64(0x9E3779B97F4A7C15)) ^ (ids.astype('u8') * np.uint64(0xD1B54A32D192ED03))
 h+=np.uint64(0x9E3779B97F4A7C15);h=(h^(h>>30))*np.uint64(0xBF58476D1CE4E5B9);h=(h^(h>>27))*np.uint64(0x94D049BB133111EB);h^=h>>31
 return -np.log(-np.log(np.minimum(np.nextafter(1.,0.),((h>>11).astype(float)+.5)/2**53)))
receipt=json.load(open('../joint27/receipt.json'))
prices=[receipt[k]['rows'][-1] for k in ('ab/3mix','ba/0mix')]
assert all(r['generated']==1536 for r in prices)
cost=np.zeros(8);weight=np.zeros(8);resid=0;n=0
for r in prices:
 w=np.array(r['widths']);cost+=w*r['ms'];weight+=w;resid+=r['tg_ms']-w@r['ms'];n+=sum(w)
ms=cost/np.maximum(weight,1)+resid/n
print('prices',ms.round(3),weight,'overhead',resid/n);counts=np.array([3,5,7]);price=ms[counts];assert (price>10).all()
truth=[];starts=[];i=0
for key,inp in inputs.items():
 ys=json.load(open(D/(key+'.ids')));r=json.load(open(D/(key+'.json')));m=len(ys)-1;starts.append(i);a=z[i:i+m];assert len(a)==m and (a['pos']==len(inp)+np.arange(m)).all() and (a['anchor']==ys[:-1]).all();truth.extend(np.array(ys+[-1]*7)[np.arange(m)[:,None]+np.arange(1,8)]);i+=m

assert i==len(z) and r['generated']==1536
if seed==42:print('paired warm output',r['output_sha256']==prices[0]['output_sha256'])
starts.append(i);t=np.array(truth);ids=z['ids'];s=z['edges'];eq=ids==t[:,:,None];g=gumbel((z['pos'][:,None]+np.arange(7))[:,:,None],ids);assert (np.diff(np.sort(ids,axis=-1),axis=-1)>0).all()
rec=np.dtype([('pos','u8'),('n','u8'),('top',[('id','i4'),('l','f4')],(6,20)),('out','i4',6)])
x=np.fromfile(D/'target.bin',rec);assert np.all(x['n']==6)
l=x['top']['l'].astype(float);prob=np.exp(l-l.max(2,keepdims=True));prob/=prob.sum(2,keepdims=True)
keep=np.ones_like(prob,bool);keep[:,:,1:]=prob.cumsum(2)[:,:,:-1]<np.float32(.95)
win=(np.where(keep,l,-np.inf)+gumbel((x['pos'][:,None]+np.arange(6,dtype='u8'))[:,:,None],x['top']['id'])).argmax(-1)
assert np.array_equal(np.take_along_axis(x['top']['id'],win[:,:,None],2)[:,:,0],x['out'])
p=0;acc=0
for row in x:
 assert p<i and row['pos']==z['pos'][p]
 b=0;hit=0
 for d in range(5):
  b=s[p,d,b].argmax()
  if ids[p,d,b]!=row['out'][d]:break
  hit+=1
 n=min(hit+1,i-p);assert (row['out'][:n]==ys[p+1:p+1+n]).all()
 acc+=hit;p+=1+hit
print('raw',len(x),acc,'native',r['offered']//5,r['accept'],'truncated',p-i)
assert len(x)*5==r['offered'] and acc==r['accept'] and p>=i
for temp in [1.5]:
 log=(s+.70*g[:,:,None,:])/temp;log[:,0,1:,:]=0;log-=np.logaddexp.reduce(log,axis=3,keepdims=True)
 def build(i):
  w=log[i];q=[]
  def branch(path,cost):
   d=len(path)
   if d==7:return
   row=w[d,path[-1] if path else 0]
   for b in np.argsort(-row)[:7]:heapq.heappush(q,(cost-row[b],path+(int(b),)))
  branch((),0);p=();v=0;line=[];tree=[];out=[]
  for d in range(7):
   row=w[d,p[-1] if p else 0];b=np.argmax(row);p=p+(b,);v+=row[b];line.append((p,v));c,r=heapq.heappop(q);tree.append((r,-c));branch(r,c)
  for n in counts:
   def fork(d,r):
    p,v=line[d-1];row=w[d,p[-1]];b=np.argsort(-row)[1];alt=[]
    for k in range(d,d+r):
     row=w[k,p[-1]];b=b if d==k else np.argmax(row);p=p+(b,);v+=row[b];alt.append((p,v))
    return line[:n-r]+alt
   def expected(paths):return sum(np.exp(v) for p,v in paths)
   def evaluate(paths):return expected(paths)+1,1+sum(all(eq[i,j,b] for j,b in enumerate(p)) for p,v in paths)
   def best(pairs):return max(pairs,key=expected,default=line[:n])
   forks=best(fork(d,r) for d in range(1,n,2) for r in range(2,n-d,2));anyfork=best(fork(d,r) for d in range(1,n) for r in range(1,n-d))
   out.append([evaluate(x) for x in [line[:n],forks,anyfork,tree[:n]]])
  return out
 a=np.array([build(i) for i in range(len(z))]);print('seed',seed,'temp',temp)
 for alt in (3,):
  for tax in (0,.5,1.,1.65,1e6):
   cost=price[:,None]+[0,tax];x=a[:,:,[0,alt],:];pred=(x[:,:,:,0]/cost).reshape(len(z),-1);idx=pred.argmax(1);paid=cost.ravel()[idx];advance=x[:,:,:,1].reshape(len(z),-1)[np.arange(len(z)),idx].astype(int)
   times=[];cnt=0;forks=0
   for lo,hi in zip(starts,starts[1:]):
    p=lo;ts=0
    while p<hi:ts+=paid[p];cnt+=1;forks+=idx[p]%2;p+=advance[p]
    times.append(ts)
   print(alt,tax,round(len(z)*1000/sum(times),2),forks,cnt,np.round(times).astype(int))
