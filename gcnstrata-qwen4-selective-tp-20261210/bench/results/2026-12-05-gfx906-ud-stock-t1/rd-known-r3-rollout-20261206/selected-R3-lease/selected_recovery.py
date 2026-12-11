"""Read-only qualified R3 verifier for isolated CPU builds. No action on import.

Root must bind this template to actual completed R3 deployment receipts.
Caller holds the exclusive gpu.lock; this helper does not stop or start anything.
"""
from pathlib import Path
import hashlib,importlib.util,json,os,re,subprocess,sys
D=Path(__file__).resolve().parent
KIT=D/'selected-recovery'
PINS_SHA='19e0c383b0e511cf64d9b6e3e0c7eabe9374cae11416909042f060b3fadfba81'  # BIND_ACTUAL_PINS_SHA
DEPLOYED_SHA='9009795e3803786dc381f7534e7e861135a614b07a3f06e48386827726e0b43d'  # BIND_ACTUAL_DEPLOYED_SHA
RUNTIME_SHA='01d30ae3b95e80fd2e5d4ee328535721ea5f067efb5acccdf21b9b3a8fdc2caf'  # BIND_REVIEWED_RUNTIME_SHA
COMMIT='d3d6d78cf139495a93c4ebeeaf8a603375d0d8ae'
ELF='322c3e3c597d328f0bc63b1514c237d52793909243270e55f873e93eae685188'

def sha(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def require(ok,message):
    if not ok:raise RuntimeError(message)

def verify(out):
    require(all(isinstance(x,str) and re.fullmatch('[0-9a-f]{64}',x) for x in (PINS_SHA,DEPLOYED_SHA,RUNTIME_SHA)),
            'SELECTED_R3_RECOVERY_UNBOUND: actual completed rollout and fresh identity pins required')
    require(not sys.flags.optimize and not os.environ.get('PYTHONOPTIMIZE'),'Python optimization forbidden')
    require(os.uname().nodename.split('.')[0]=='amude','selected recovery verification only on amude')
    out=Path(out)
    require(out.is_absolute() and not out.exists() and not out.is_symlink(),'new absolute identity output required')
    runtime=KIT/'t1_lease_runtime.py';pinfile=KIT/'t1-lease-pins.json'
    require(runtime.is_file() and not runtime.is_symlink() and sha(runtime)==RUNTIME_SHA,'recovery runtime pin changed')
    require(pinfile.is_file() and not pinfile.is_symlink() and sha(pinfile)==PINS_SHA,'selected R3 lease pins changed')
    pins=json.loads(pinfile.read_text())
    manifest_path=KIT/'kit-manifest.json'
    require(manifest_path.is_file() and not manifest_path.is_symlink(),'selected R3 kit manifest missing')
    manifest=json.loads(manifest_path.read_text())
    require(manifest['schema']=='selected-T1-KNOWN-R3-lease-kit-v1' and manifest['frozen'] is True
            and manifest['selected_commit']==COMMIT and manifest['deployed_sha256']==DEPLOYED_SHA,'wrong selected R3 kit')
    require(manifest['files']['t1-lease-pins.json']==PINS_SHA and manifest['files']['t1_lease_runtime.py']==RUNTIME_SHA,
            'kit and helper bindings differ')
    for name,pin in manifest['files'].items():
        require('/'not in name and name not in('.','..'),'unsafe kit file')
        path=KIT/name;require(path.is_file() and not path.is_symlink() and sha(path)==pin,'kit closure changed: '+name)
    require(sha(Path(__file__))==manifest['files']['selected_recovery.py'],'top-level helper differs from bound kit')
    require(pins['schema']=='actual-selected-stock-t1-known-r3-lease-v1','wrong recovery schema')
    require(pins['deployed_sha256']==DEPLOYED_SHA and pins['selected']['commit']==COMMIT
            and pins['selected']['ELF']==ELF and pins['selected']['KNOWN_PP4'] is True,'wrong selected R3 identity')
    require(pins['automatic_I15_fallback'] is False and pins['automatic_previous_baseline_fallback'] is False,
            'automatic historical recovery is forbidden')
    require(Path('/proc/sys/vm/compact_unevictable_allowed').read_text().strip()=='0','compact0 changed')
    spec=importlib.util.spec_from_file_location('_pinned_selected_r3_lease_runtime',runtime)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    for name,pin in pins['kit_files'].items():
        require('/'not in name and name not in('.','..'),'unsafe kit file')
        module.pinned(KIT/name,pin)
    require(pins['kit_files']['t1_lease_runtime.py']==RUNTIME_SHA,'runtime self pin mismatch')
    identity=module.verify_selected(pins,out,out.with_name(out.name+'.status'))
    names=subprocess.check_output(['docker','ps','--format','{{.Names}}'],text=True,timeout=20).splitlines()
    require(names==['strata-api'],'selected R3 must be sole running container')
    container=json.loads(subprocess.check_output(['docker','inspect','strata-api'],text=True,timeout=20))[0]
    require(container['State']['Running'] and container['State']['Health']['Status']=='healthy','selected R3 not healthy')
    return dict(container_id=container['Id'],image_id=container['Image'],running_containers=names,identity=identity)
