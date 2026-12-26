# Bash: . ~/strata-rd/bin/env.sh TREE  (the selected build's src directory)
# MC remains the default. For H5 set STRATA_MODEL and STRATA_WEIGHTS_RECEIPT
# as documented in tools/nemo_bench/README.md. Never infer weights from TREE.
_tree=${1:?usage: . env.sh TREE}
_mc=/home/radneon/models-nvme/nemochonk-nano-95b-a7b-mc/NemoChonk-Nano-95B-A7B-Preview-MC-MXFP4-Q8_0.gguf
p=${STRATA_MODEL-$_mc}
[[ $p == /* && -f $p ]] || { echo "env.sh: unexpected model at $p" >&2; return 1; }
_policy=$(python3 - "$_tree/serve/nemo/__main__.py" "$p" "$_mc" "${STRATA_WEIGHTS_RECEIPT:-}" <<'PY'
import ast, json, os, sys
from pathlib import Path

source, model, mc, receipt = sys.argv[1:]
sha = 'dd96f7cb789fe9096604dbefa5b8efb31926c3746e04facdc7b254f126d34fd0'
if model != mc:
    sha = 'c2fd1d7ac804df54ec06fb0dc3c4aa2d73ee53dd14fef1ab7f7447064fd6214d'
st = os.stat(model)
native = st.st_size == 56829362624 and model != mc
if native:
    sha = '97ba44d101dc98e6460f0b99aae3d8c300ab2f69984beac4764c6e752b6dd70c'
elif st.st_size != 55168915904:
    sys.exit('env.sh: wrong model extent')
if receipt or model != mc:
    expected = dict(identity=[st.st_dev, st.st_ino, st.st_size, st.st_ctime_ns], sha=sha)
    if native:
        expected['blake3'] = '6eccc311a78e87ad7e3600631dd59a931a4ef98776aff58593badec4e3b27e49'
    if not receipt or json.loads(Path(receipt).read_text()) != expected:
        sys.exit('env.sh: missing or mismatched weights receipt')

module = ast.parse(Path(source).read_text())
# No imports or execution of the adapter. Reject competing assignments and
# module-level mutations (e.g. QUALIFIED.update(...)) rather than guessing.
uses = [node for node in module.body if not isinstance(node, (ast.FunctionDef, ast.ClassDef))
        if any(isinstance(n, ast.Name) and n.id == 'QUALIFIED' for n in ast.walk(node))]
if (len(uses) != 1 or not isinstance(uses[0], ast.Assign) or len(uses[0].targets) != 1
        or not isinstance(uses[0].targets[0], ast.Name) or uses[0].targets[0].id != 'QUALIFIED'
        or not isinstance(uses[0].value, ast.Dict)):
    sys.exit('env.sh: expected one literal QUALIFIED dict')
literal = uses[0].value
flags = ast.literal_eval(literal)
d10 = {'NEMO_MTP': '1', 'NEMO_LOCK_EMBED': '1'}
d9 = dict(d10, NEMO_CHUNK='8192', NEMO_MICRO='256', NEMO_DSA_MQA='4', NEMO_Q8_FAST='2')
for key in ('BALANCE BRANCH CDF CHAIN DSA_FUSE DSA_RADIX DSA_TILE EARLY_HEAD FORK GDP_FUSE '
            'MX_BATCH MX_PLANE PIPE_KV Q8I SPLIT_HEAD TOP1 TOPK WIDE').split():
    d9['NEMO_' + key] = '1'
if len(literal.keys) != len(flags) or flags not in (d9, d10):
    sys.exit('env.sh: unsupported QUALIFIED policy')
print('STRATA_POLICY=' + ('D9' if flags == d9 else 'D10'))
print('STRATA_MODEL_SHA256=' + sha)
for k, v in flags.items():
    if k != 'NEMO_LOCK_EMBED':  # lab processes have an 8 MiB memlock limit
        print(f'{k}={v}')
PY
) || return 1
for _v in "${!NEMO_@}"; do unset "$_v" || return 1; done
while IFS= read -r _v; do export "$_v" || return 1; done <<< "$_policy"
export p OPENBLAS_NUM_THREADS=1
unset _policy _tree _mc _v
