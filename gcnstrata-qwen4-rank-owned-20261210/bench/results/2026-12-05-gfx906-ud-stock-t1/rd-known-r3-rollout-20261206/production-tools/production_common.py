"""Qualified KNOWN R3 deployment helpers with exact selected R2 rollback."""
from pathlib import Path
import hashlib,json,subprocess
import known_policy as kp
import selected_r2 as r2
ROOT=Path('/home/radneon/strata-rd/ud-loopfast-20261203')
PROD=Path('/home/radneon/strata')
LAB=Path('/home/radneon/strata-rd/qwen38-looped-20261201')
BASE_COMMIT=r2.COMMIT
BASE_RELEASE=r2.RELEASE
BASE_ELF=r2.ELF
BASE_COMPOSE=r2.COMPOSE_SHA
BASE_CONFIG=r2.CONFIG_SHA
BASE_QUAL=r2.QUAL_SHA
ELF=r2.ELF
ENV=kp.ENV
SOURCE='029dfd7387da91c1e3e2596878ac8a60cb66964f36b648b2ed68fc2508396953'
SERVER='9a591aa20557e524b3a803e9aca4ab11f0cd43a03eec5081426793d5c8697496'
FRONTEND='427902685155e23ea65c2a4f9be08ad37892b1697ae6e7a476a3add02b40322d'
IMAGE='sha256:bccb7ee7e7a78274519db9a43ba63c34ddd2e74bb60f8764a8f50aaee1f2c646'
MODEL='Qwen3.8-Flash-Next-UD-Q3_K_XL-Dynamic3.1-StockT1'
LIBRARIES={'libstrata_engine.a': 'fc06aa1ef5af20d774c0c9909201b304dc9ccba4b9c9a1cc3d26360174ee65e7', 'libstrata_kernels.a': 'bf34a0f36570e76b3cebed86cfeffc45571f8e8e6e781724ffa52759b26fe0a1', 'libstrata_prefill.a': '5cfb2a4faa8ee7b70b8e175dabc1c5c0cb32b29863b0ee5b17cbb9d85d87e3af', 'libstrata_spec.a': '5dcd4607589fd6377f7b4f31519abd560549d430ac6596afb1d122a118034452'}
def sha(path):
 with Path(path).open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(path):return json.loads(Path(path).read_text())
def put(path,data):Path(path).open('x').write(json.dumps(data,ensure_ascii=False,indent=2)+'\n')
def verify_previous(out):
 return r2.verify(out)
def validate_config(cfg,release):
 prefix='/src/releases/'+release.name
 assert cfg['exe']=='/qualified-strata'and cfg['model_name']==MODEL
 assert cfg['tokenizer']==prefix+'/pack/tokenizer'
 assert cfg['env']==ENV and cfg['backend']=='hip'and cfg['gpu']==[0,1,2,3]
 assert cfg['layer_split']=='10,23,36'and cfg['parallel']==1
 assert cfg['reasoning_close_retry']is True and cfg['reasoning_tool_literals_plain']is True
 assert cfg['idle_unload_s']==0
 args=cfg['args'];assert '--loop-adapter'not in args and '--serve'not in args
 required={'--pack':prefix+'/pack','--native':prefix+'/native-view/Qwen3.8-Flash-Next-UD-Q3_K_XL-00001-of-00004.gguf','--expert-profile':prefix+'/expert-profile.bin','--ple-io':'mmap','--expert-cache':'3300','--kv':'int8','--kv-resident':'32768','--max-context':'393216','--rope-scaling':'yarn','--rope-scale':'1.5','--yarn-orig-ctx':'262144','--prefill':'4096','--layer-split':'10,23,36','--vram-reserve-mib':'1600','--vram-reserve-later-mib':'2300','--pipeline-windows':'2','--adapt-every':'0','--pcie-frac':'0','--aux-cpus':'16-31','--mtp':'/b3/mtp','--mtp-draft-vocab':'/b3/mtp/draft_vocab_cyrillic.bin','--spec':'6','--mtp-max-t':'2','--mtp-window':'16384','--conversation-cache-mib':'2048','--conversation-cache-slots':'6','--conversation-cache-min-tokens':'4096','--suffix-draft':'0'}
 for flag,value in required.items():assert args.count(flag)==1 and args[args.index(flag)+1]==value,flag
 switches=['--no-prefill-borrow','--mmap-experts','--trim-stage-weights']
 for flag in switches:assert args.count(flag)==1,flag
 assert len(args)==2*len(required)+len(switches),'unexpected runtime arguments'
 assert not any(k in cfg for k in ('api_key','reasoning_end_token_aware'))
 return args

PRODUCTION_TOOL_FILES=('production_common.py','known_policy.py','selected_r2.py','prepare_release_known.py','promote_known.py','verify_selected_known.py','http_smoke_known.py')
def verify_tools(directory,digest,commit,proof_sha256):
 directory=Path(directory);assert sha(directory/'production-tools-manifest.json')==digest
 m=read(directory/'production-tools-manifest.json')
 assert m['schema']=='stock-t1-known-r3-production-tools-v1'and m['commit']==commit
 assert m['root_qualification_sha256']==proof_sha256==kp.PROOF_SHA
 assert m['selected_R2_deployed_sha256']==r2.DEPLOYED_SHA
 assert set(m['files'])==set(PRODUCTION_TOOL_FILES)
 for name,value in m['files'].items():
  assert '/'not in name and not(directory/name).is_symlink()and sha(directory/name)==value,name
 return m
