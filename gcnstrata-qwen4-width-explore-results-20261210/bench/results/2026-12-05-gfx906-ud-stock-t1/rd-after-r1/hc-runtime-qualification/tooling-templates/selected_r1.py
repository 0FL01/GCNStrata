"""Pinned current T1R1 verifier invocation. Read-only; no stop/start or fallback."""
from pathlib import Path
import hashlib
import json
import subprocess

ROOT=Path('/home/radneon/strata-rd/ud-loopfast-20261203')
PROD=Path('/home/radneon/strata')
RELEASE=PROD/'releases/gfx906-ud31-stock-t1-pw2-r1-9b506394-20261205'
COMMIT='9b506394674ac6165c06005c78295221365a50fa'
ELF='404b3d414bf4e18f9c48c631ced8c4703b706641cb1c7fa834a728ab3fe819fb'
COMPOSE_SHA='3ca29cf1a5d95379ef5f0d47a01643e7c958bb99f847bc2da8ba023b11ebd763'
CONFIG=PROD/'configs/qwen38-ud31-stock-t1-pw2-9b506394-20261205.json'
CONFIG_SHA='b6bc36d5f70912ae91f8358512993d772193fb69316f300f15b295fc568afafc'
QUAL_SHA='b54a35d88623114af8089c6a37c8354e7e5f393217119501c7b061dd3c3e3554'
DEPLOYED=ROOT/'deploy-stock-t1-9b506394-v1/deployed.json'
DEPLOYED_SHA='2292131d49b24255022faffd3686c7bab1c49cb2e7d566c30bcc619e7fe98133'
TOOLS=ROOT/'t1-pw2-production-tools-9b506394-v1'
TOOLS_SHA='4ddca5fd9eb8fe2bbfa02cb405aeedd49a91c958772c8cd64df04feba1b847f4'
TOOL_FILES={
 'http_smoke_t1.py':'cd8b9994623f90048bdc8efc70f17fda8b87192fad7da7e147e66b64ac2f078b',
 'prepare_release_t1.py':'827fb2859b993ac3342ef06344238204022fb1db05baaf4665cab72f9881ec4d',
 'production_common.py':'5c155b0f9d060f18e46765489f6c0d198793a9f6cd5627f5f0e302e4e15b358f',
 'promote_t1.py':'be68f13c56ec385a0bcc938791ae33b77e2eae4eda94165f8466327d8966663c',
 'verify_selected_t1.py':'8f48213d281d6a5eb61383e52c341b8513908cce925a80004dd15a47d1282a53',
}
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
    assert deployed['status']=='QUALIFIED_STOCK_T1_SELECTED'and deployed['commit']==COMMIT
    assert deployed['actual_ELF']==ELF and deployed['release']==str(RELEASE)
    assert deployed['qualification_sha256']==QUAL_SHA and deployed['config_sha256']==CONFIG_SHA
    assert deployed['compose_sha256']==COMPOSE_SHA
    check(PROD/'compose.yaml',COMPOSE_SHA);check(CONFIG,CONFIG_SHA);check(RELEASE/'qualification.json',QUAL_SHA)
    check(ROOT/'qualified-compose-stock-t1-9b506394.yaml',COMPOSE_SHA)
    check(TOOLS/'production-tools-manifest.json',TOOLS_SHA)
    tm=json.loads((TOOLS/'production-tools-manifest.json').read_text());assert tm['files']==TOOL_FILES
    for name,digest in TOOL_FILES.items():check(TOOLS/name,digest)
    check(PROD/'stratactl',OPERATOR_SHA)
    names=subprocess.check_output(['docker','ps','--format','{{.Names}}'],text=True,timeout=20).splitlines()
    assert names==['strata-api'],'expected sole selected T1R1 container'
    subprocess.run(['python3','-B',str(TOOLS/'verify_selected_t1.py'),'--release',str(RELEASE),
                    '--compose-sha256',COMPOSE_SHA,'--qualification-sha256',QUAL_SHA,
                    '--config-sha256',CONFIG_SHA,'--out',str(out)],
                   check=True,stdout=subprocess.DEVNULL,timeout=120)
    identity=json.loads(out.read_text())
    assert identity['status']=='ACTUAL_SELECTED_STOCK_T1_IDENTITY_PASS'
    assert identity['release']==str(RELEASE)and identity['commit']==COMMIT and identity['actual_elf']==ELF
    assert identity['compose_sha256']==COMPOSE_SHA and identity['qualification_sha256']==QUAL_SHA and identity['config_sha256']==CONFIG_SHA
    container=json.loads(subprocess.check_output(['docker','inspect','strata-api'],text=True,timeout=20))[0]
    assert container['State']['Running']and container['State']['Health']['Status']=='healthy'
    return dict(container_id=container['Id'],image_id=container['Image'],running_containers=names,identity=identity)
