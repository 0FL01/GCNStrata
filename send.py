import subprocess,base64,sys
blob=subprocess.check_output(['tar','czf','-','src/nemo','serve/nemo','tools/nemo_oracle'])
s='''set -eo pipefail
cd ~/strata-rd/d7-20261219/GV
L=~/strata-rd/d5-20261218
base64 -d <<'DATA' | $L/build.sh gv_time
'''+base64.encodebytes(blob).decode()+'''DATA
for n in 0 8192 cap:0010 cap:0013; do
 f=$PWD/t_$n
 APIMODE=1 DECENV=NEMO_CHAIN_TIMES=1 $L/gpujob 360 $L/dec.sh $L/eng/gv_time "$f" gv "$n" 384
 cat "$f"; grep 'pipe3 ' "$f.eng" | tail -2; grep '^GV ' "$f.eng" | tail -3
done
'''
# Feed a literal bash heredoc through the local shell.
subprocess.run(['bash'],input="ssh -F ~/.config/strata-mi50-lain/ssh.conf amude 'bash -s' <<'REMOTE'\n"+s+"REMOTE\n",text=True,check=True)
