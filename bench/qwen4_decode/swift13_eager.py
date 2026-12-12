"""Prepare private matched arms from swift13-defer, without launching a GPU job.

Run in the new lab root after building and recording elf.sha. The generated
native.py retains the original corpus/config pins and schedule parity checks.
"""
import re
import sys
from pathlib import Path

source = sys.argv[1]
sha = Path('elf.sha').read_text().split()[0]
assert re.fullmatch('[a-f0-9]{40}', source) and re.fullmatch('[a-f0-9]{64}', sha)
base = Path('../swift13-defer')
s = (base / 'native.py').read_text()
s = s.replace('9cb5955daf1b1ce652697d2eab7b20ff97f4481e', source)
s = s.replace('2363a24a8aad70038a29c8daa9fcf19a76a4eadb00931881120c6703fdb5d12c', sha)
a = s.index("modes={'clean':None}")
b = s.index('for ordinal,tag', a)
s = s[:a] + """modes={'clean':None,'sham':'0:2:0:8:1:0','body':'0:2:5:8:1:0','wire':'0:2:5:8:1:1'}
tags=['sham','body','wire']
assert len(sys.argv)==3
""" + s[b:]
s = s.replace("env['STRATA_OFF13_QUEUE']='1';env['STRATA_OFF13_DEFER']='1'", "env['STRATA_OFF13_EAGER']='1'")
assert source in s and sha in s and 'STRATA_OFF13_EAGER' in s
s += '''
  q.need(any(x=='EAGER13_READY owner=2 layers=20,24,28 width=2048 bytes=98368' for x in log),'PP2 mapped mailbox')
  late=[x.split() for x in log if x.startswith('EAGER13 ')]
  q.need([x[1:3] for x in late]==[x[1:3] for x in obs], 'eager coverage')
  q.need(all(len(x)==16 and (int(x[14])==-1)==bool(int(x[2])%2) for x in late),'eager TP4 census')
'''
price = (base / 'price.py').read_text() + '''
# OFF13 verify = acceptance/STOP decision; joined excludes timing collection.
# EAGER13 times in ms since begin. helpers = host observed TP4 publication,
# before owner drains/helper launches; -1 for odd widths. done is observed
# completion, not enqueue. Tap-ready is observed by acquire, not a GPU clock.
# Decision and joined deltas use identical (position,width) pairs vs sham.
reference=None
for a,obs in data.items():
 lines=(a/'native.private.log').read_text().splitlines()
 late=[list(map(float,x.split()[1:])) for x in lines if x.startswith('EAGER13 ')][seed:]
 assert [x[:2] for x in late]==[x[:2] for x in obs]
 assert all(len(x)==15 and all(map(math.isfinite,x)) and x[2]<=x[3]<=x[4]<=x[7] and x[6]<=x[7] for x in late)
 if reference is None:
  assert a.name=='1-sham'
  reference=late
 assert [x[:2] for x in reference]==[x[:2] for x in late]
 for width in [0]+sorted(set(int(x[1]) for x in late)):
  rows=[x for x in late if not width or x[1]==width]
  tp=[x for x in rows if x[5]>=0]
  stats=dict(n=len(rows),tp4=len(tp),before_tp4=sum(int(x[13]) for x in tp),before_decision=sum(int(x[14]) for x in rows),
             tp4_slack=m([x[5]-x[4] for x in tp]) if tp else None,decision_slack=m([x[6]-x[4] for x in rows]),
             **dict(zip(('tap_ready','submitted','done','decision','joined','tap_h2d','encode','body','residual_d2h','residual_h2d'),
                        [m([x[i] for x in rows]) for i in (2,3,4,6,7,8,9,10,11,12)])))
  ctrl=[x for x in reference if not width or x[1]==width]
  for key,values in [('tap_ready',[x[2] for x in rows]),('tp4_publish',[x[5] for x in tp]),
                     ('tp4_budget',[x[5]-x[2] for x in tp]),('tp4_slack',[x[5]-x[4] for x in tp]),
                     ('ready_to_done',[x[4]-x[2] for x in rows]),('decision',[x[6] for x in rows]),
                     ('decision_delta',[x[6]-y[6] for x,y in zip(rows,ctrl)]),
                     ('joined_delta',[x[7]-y[7] for x,y in zip(rows,ctrl)])]:
   if values:
    stats[key+'_p50']=st.median(values)
    stats[key+'_p95']=pct(values,.95)
    stats[key+'_mean']=m(values)
  metrics[a.name+'-eager-T'+str(width)]=stats
  if not width:print(a.name,stats)
(root/'prices.json').write_text(json.dumps(metrics,indent=2)+chr(10))
'''
for name, text in [('native.py', s), ('price.py', price)]:
    compile(text, name, 'exec')
    with open(name, 'x') as out:
        out.write(text)
