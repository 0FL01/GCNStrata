"""Pinned current T1R2 verifier invocation. Read-only; no stop/start or fallback."""
from pathlib import Path
import hashlib
import json
import subprocess

ROOT=Path('/home/radneon/strata-rd/ud-loopfast-20261203')
PROD=Path('/home/radneon/strata')
RELEASE=PROD/'releases/gfx906-ud31-stock-t1-hc-r2-982eaa89-20261206'
COMMIT='982eaa89ca79150e99f795ac1055e745a0afe242'
ELF='322c3e3c597d328f0bc63b1514c237d52793909243270e55f873e93eae685188'
COMPOSE_SHA='aa2f7e97e2b9b24dd4da07690b3cb696da9c3f6dd93bea164c210f13e216ae3b'
CONFIG=PROD/'configs/qwen38-ud31-stock-t1-hc-982eaa89-20261206.json'
CONFIG_SHA='c9a0c9e5c410bad89f93e3a2e0a7ee51ca6a23a68ea5bc6d318a93e1f908749f'
QUAL_SHA='f193551f577db73bae5398ba8005475fa78125a9a3c5023b02b89f4f1e07e77e'
DEPLOYED=ROOT/'deploy-stock-t1-hc-982eaa89-v1/deployed.json'
DEPLOYED_SHA='91b99160738ea67b19c350dd47c896688df04149a6f9dfd3b04b9964dd8168b0'
TOOLS=ROOT/'t1-hc-production-tools-982eaa89-v1'
TOOLS_SHA='529dbd937add862301608338d156c25c40975b50ed79cbc89e31983bdbb680be'
TOOL_FILES={'hc_policy.py': '189857d6b3da8ec9d81d52fed74ac77a8bd88de9f2c636c3480b47fd0730e777', 'http_smoke_hc.py': 'f052a41100f457004ac6d9f047a82cff007762ead9fc577bc135ff055e21c987', 'prepare_release_hc.py': '51be06466c2706eff5e0dc8781eca2f944b7856c07ea1cacb19bff2dced0cf3e', 'production_common.py': '440b471b6b99678398ff4b1201ecd0cea9390ebd7475780aac2b0be9b7171259', 'promote_hc.py': '6481f84b518ba39138efba9e2884ba85ca3ae9c8216ac9131f2878c4a25eaa90', 'selected_r1.py': '4a48e048319c153541ba394aa716841145a1813cbafa6ae0961afea0453d59c9', 'verify_hc_gates.py': '13f062d108bc500ea9a8fe3211b441976d79958b4bd1b8d6897f8cdb790d9f1d', 'verify_selected_hc.py': 'ad780bcd830518eccd2aabb7a2d31a30334c88ad0495d39dea0666c1f9af6c87'}

OPERATOR_SHA='01b0dced081a6ee27da6394f8f4448135bf9fdec380bd903fcd0ed8a442f8fd4'


def sha(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def check(path,digest):
    assert sha(path)==digest,str(path)


def verify(out):
    """Root caller holds gpu.lock. A refused identity/idle check never mutates selection."""
    out=Path(out);assert out.is_absolute() and not out.exists() and not out.is_symlink()
    assert Path('/proc/sys/vm/compact_unevictable_allowed').read_text().strip()=='0'
    check(DEPLOYED,DEPLOYED_SHA);deployed=json.loads(DEPLOYED.read_text())
    assert deployed['status']=='QUALIFIED_STOCK_T1_HC_SELECTED'and deployed['commit']==COMMIT
    assert deployed['actual_ELF']==ELF and deployed['release']==str(RELEASE)
    assert deployed['qualification_sha256']==QUAL_SHA and deployed['config_sha256']==CONFIG_SHA
    assert deployed['compose_sha256']==COMPOSE_SHA
    check(PROD/'compose.yaml',COMPOSE_SHA);check(CONFIG,CONFIG_SHA);check(RELEASE/'qualification.json',QUAL_SHA)
    check(ROOT/'qualified-compose-stock-t1-hc-982eaa89.yaml',COMPOSE_SHA)
    check(TOOLS/'production-tools-manifest.json',TOOLS_SHA)
    tm=json.loads((TOOLS/'production-tools-manifest.json').read_text());assert tm['files']==TOOL_FILES
    for name,digest in TOOL_FILES.items():check(TOOLS/name,digest)
    check(PROD/'stratactl',OPERATOR_SHA)
    names=subprocess.check_output(['docker','ps','--format','{{.Names}}'],text=True,timeout=20).splitlines()
    assert names==['strata-api'],'expected sole selected T1R2 container'
    subprocess.run(['python3','-B',str(TOOLS/'verify_selected_hc.py'),'--release',str(RELEASE),
                    '--compose-sha256',COMPOSE_SHA,'--qualification-sha256',QUAL_SHA,
                    '--config-sha256',CONFIG_SHA,'--out',str(out)],
                   check=True,stdout=subprocess.DEVNULL,timeout=120)
    identity=json.loads(out.read_text())
    assert identity['status']=='ACTUAL_SELECTED_STOCK_T1_HC_IDENTITY_PASS'
    assert identity['release']==str(RELEASE)and identity['commit']==COMMIT and identity['actual_elf']==ELF
    assert identity['compose_sha256']==COMPOSE_SHA and identity['qualification_sha256']==QUAL_SHA and identity['config_sha256']==CONFIG_SHA
    container=json.loads(subprocess.check_output(['docker','inspect','strata-api'],text=True,timeout=20))[0]
    assert container['State']['Running']and container['State']['Health']['Status']=='healthy'
    return dict(container_id=container['Id'],image_id=container['Image'],running_containers=names,identity=identity)
