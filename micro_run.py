import subprocess
s='''set -e
cd ~/strata-rd/d7-20261219/GV
cat >micro.hip <<'CODE'
'''+open('micro.hip').read()+'''CODE
hipcc --offload-arch=gfx906 -O3 micro.hip -o micro
~/strata-rd/d5-20261218/gpujob 45 ./micro > micro.us
python3 - <<'PY2'
import statistics as st,collections
v=collections.defaultdict(list)
for line in open('micro.us'):
 n,r,j,t=line.split()
 if int(r):v[n,j].append(float(t))
for k,a in v.items():print(k,st.median(a))
PY2
'''
subprocess.run(['bash'],input="ssh -F ~/.config/strata-mi50-lain/ssh.conf amude 'bash -s' <<'REMOTE'\n"+s+"REMOTE\n",text=True,check=True)
