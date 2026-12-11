"""Pinned stock T1 production identities. Credentials never enter receipts."""
from pathlib import Path
import hashlib,json,subprocess
import hc_policy as hp
import selected_r1 as r1
ROOT=Path('/home/radneon/strata-rd/ud-loopfast-20261203')
PROD=Path('/home/radneon/strata')
LAB=Path('/home/radneon/strata-rd/qwen38-looped-20261201')
BASE_COMMIT = '9b506394674ac6165c06005c78295221365a50fa'
BASE_RELEASE = Path('/home/radneon/strata/releases/gfx906-ud31-stock-t1-pw2-r1-9b506394-20261205')
BASE_ELF = '404b3d414bf4e18f9c48c631ced8c4703b706641cb1c7fa834a728ab3fe819fb'
BASE_COMPOSE = '3ca29cf1a5d95379ef5f0d47a01643e7c958bb99f847bc2da8ba023b11ebd763'
BASE_CONFIG = 'b6bc36d5f70912ae91f8358512993d772193fb69316f300f15b295fc568afafc'
BASE_QUAL = 'b54a35d88623114af8089c6a37c8354e7e5f393217119501c7b061dd3c3e3554'
ELF = '322c3e3c597d328f0bc63b1514c237d52793909243270e55f873e93eae685188'
SOURCE = '029dfd7387da91c1e3e2596878ac8a60cb66964f36b648b2ed68fc2508396953'
SERVER='9a591aa20557e524b3a803e9aca4ab11f0cd43a03eec5081426793d5c8697496'
FRONTEND='427902685155e23ea65c2a4f9be08ad37892b1697ae6e7a476a3add02b40322d'
IMAGE='sha256:bccb7ee7e7a78274519db9a43ba63c34ddd2e74bb60f8764a8f50aaee1f2c646'
MODEL='Qwen3.8-Flash-Next-UD-Q3_K_XL-Dynamic3.1-StockT1'
LIBRARIES = {'libstrata_engine.a': 'fc06aa1ef5af20d774c0c9909201b304dc9ccba4b9c9a1cc3d26360174ee65e7', 'libstrata_kernels.a': 'bf34a0f36570e76b3cebed86cfeffc45571f8e8e6e781724ffa52759b26fe0a1', 'libstrata_prefill.a': '5cfb2a4faa8ee7b70b8e175dabc1c5c0cb32b29863b0ee5b17cbb9d85d87e3af', 'libstrata_spec.a': '5dcd4607589fd6377f7b4f31519abd560549d430ac6596afb1d122a118034452'}
ENV = {'DO_NOT_TRACK': '1', 'HF_HUB_DISABLE_TELEMETRY': '1', 'STRATA_DISABLE_TELEMETRY': '1', 'STRATA_Q4_0_MMQ': '1', 'STRATA_GFX906_SCORES_LONG': '1', 'STRATA_MMQ_DIRECT': '1', 'STRATA_MMQ_RING_DIRECT': '0', 'STRATA_STAGER_THREADS': '4', 'STRATA_STAGER_RING': '16', 'STRATA_STAGER_BATCH': '4', 'STRATA_GDN_SEG': '1', 'STRATA_NO_PCIE_GROUP': '1', 'STRATA_LOOP_CPU_ROLE_VIEW_IQ': '1', 'STRATA_Q5_0_MMQ': '1', 'STRATA_DEQUANT_WIDE': '1', 'STRATA_VERIFY_ALL_RESIDENT': '0', 'STRATA_GFX906_Q6_DENSE': '1', 'STRATA_GFX906_BF16_DENSE_W2': '1', 'STRATA_MMQ_DIRECT_UD': '1', 'STRATA_MMQ_DIRECT_LOG': '0', 'STRATA_VERIFY_NO_PCIE_STAGING': '1', 'STRATA_HTTP_BUDGET_NATURAL_DONE': '1', 'STRATA_GFX906_Q5_DOWN_LDS': '1', 'STRATA_ROUTE_TAIL_SKIP': '0', 'STRATA_UD_T1_CPU_ROLE_VIEW': '1', 'STRATA_PENALTY_PW2': '1', 'STRATA_KNOWN_PP4': '0', 'STRATA_MTP_STAGE0': '0', 'STRATA_PIPELINE_COUPLED': '0', 'STRATA_HC_BF16_N4_SHORT': '1', 'STRATA_HC_BF16_N4_DIRECT_SHORT': '1', 'STRATA_UD_T1_HC_N4_SHORT': '1'}
def sha(path):
 with Path(path).open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(path):return json.loads(Path(path).read_text())
def put(path,data):Path(path).open('x').write(json.dumps(data,ensure_ascii=False,indent=2)+'\n')
def verify_previous(out):
 return r1.verify(out)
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

BUILD_BASE_COMMIT = "ef72eed8cf764cc9f1d6b836504dfc3d4ec60c8a"
BUILD_ASSET_RELEASE = "/home/radneon/strata/releases/gfx906-ud-loopfast-i15-ef72eed8-20261203"
PRODUCTION_TOOL_FILES = ('production_common.py', 'prepare_release_hc.py', 'verify_selected_hc.py', 'promote_hc.py', 'http_smoke_hc.py', 'hc_policy.py', 'selected_r1.py', 'verify_hc_gates.py')
def verify_tools(directory,digest,commit,proof_sha256):
 directory=Path(directory);assert sha(directory/'production-tools-manifest.json')==digest
 m=read(directory/'production-tools-manifest.json')
 assert m['schema']=='stock-t1-hc-v5-production-tools-v1'and m['commit']==commit
 assert m['root_qualification_sha256']==proof_sha256 and m['selected_R1_deployed_sha256']==r1.DEPLOYED_SHA
 assert set(m['files'])==set(PRODUCTION_TOOL_FILES)
 for name,value in m['files'].items():
  assert '/'not in name and not(directory/name).is_symlink()and sha(directory/name)==value,name
 return m
