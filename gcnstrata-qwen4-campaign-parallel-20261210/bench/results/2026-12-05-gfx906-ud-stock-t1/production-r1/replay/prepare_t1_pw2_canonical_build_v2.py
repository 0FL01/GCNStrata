#!/usr/bin/env python3
"""Version the canonical builder's erroneous archive inventory; preserve v1 failure."""
from pathlib import Path
import hashlib,io,json,tarfile
A=Path('/home/opencode/ai/strata-mi50-lain/artifacts/ud-loopfast-20261203');D=A/'t1-pw2-release-preparation-v1/canonical-9b506394674a'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
analysis=json.loads((D/'failed-build-v1/root-analysis.json').read_text())
assert analysis['status']=='FAILED_CANONICAL_BUILD_V1_PRESERVED_NINE_LIBRARY_INVENTORY_EXACT'and analysis['production_unchanged']
inventories=list(analysis['inventory'].values());assert all(x['libraries']==inventories[0]['libraries']for x in inventories)
all_libraries={n:v['sha256']for n,v in inventories[0]['libraries'].items()};assert len(all_libraries)==9
assert set(all_libraries)=={'libstrata_core.a','libstrata_engine.a','libstrata_kernels.a','libstrata_kernels_cpu.a','libstrata_mmq.a','libstrata_mmq_w4a4.a','libstrata_prefill.a','libstrata_qwen35.a','libstrata_spec.a'}
old=json.loads((D/'tools/build-tools-manifest.json').read_text());data={n:(D/'tools'/n).read_bytes()for n in old['files']}
assert all(hashlib.sha256(data[n]).hexdigest()==h for n,h in old['files'].items())
name='build_main_t1_v4_delta.py';s=data[name].decode();assert hashlib.sha256(data[name]).hexdigest()=='adf1f53be44f35b7316dc60a0f6b3a2f368edf78dd8509c0e872a374de993c46'
def rep(a,b):
 global s
 assert s.count(a)==1,a;s=s.replace(a,b,1)
rep('D = Path(__file__).resolve().parent','D = Path(__file__).resolve().parent\n\n# All nine archives are pinned from actual I15, isolated v4 and the failed v1 build.\nALL_STATIC_LIBRARIES = '+repr(all_libraries))
rep('commit[:12] + "-tools")','commit[:12] + "-tools-v2")')
rep('c.require(actual_names == set(c.LIBRARIES), "static library set differs from four-library I15 contract")',
'''c.require(actual_names == set(ALL_STATIC_LIBRARIES), "static library set differs from actual nine-library I15 inventory")
        complete_libraries = {name: c.sha(build / name) for name in sorted(ALL_STATIC_LIBRARIES)}
        c.require(complete_libraries == ALL_STATIC_LIBRARIES, "canonical archive bytes differ from pinned I15/v4 inventory")
        for donor in (base_build, isolated):
            c.require({p.name for p in donor.glob("libstrata_*.a")} == set(ALL_STATIC_LIBRARIES), "donor archive inventory changed")
            c.require({name: c.sha(donor / name) for name in sorted(ALL_STATIC_LIBRARIES)} == ALL_STATIC_LIBRARIES, "donor archive bytes changed")''')
rep('"all_four_libraries_byte_identical_to_I15": True,','"all_four_libraries_byte_identical_to_I15": True,\n            "all_nine_static_libraries_byte_identical_to_I15_and_isolated_v4": True,\n            "complete_static_libraries": complete_libraries,')
rep('sorted({"strata": c.EXPECTED_ELF, **libraries}.items())','sorted({"strata": c.EXPECTED_ELF, **complete_libraries}.items())')
compile(s,name,'exec');data[name]=s.encode()
manifest=dict(old,files={n:hashlib.sha256(b).hexdigest()for n,b in sorted(data.items())},
 observer_revision='v2 exact nine-library inventory; four original hot-library pins retained',
 preserved_v1_failure_report_sha256=sha(D/'failed-build-v1/root-analysis.json'))
data['build-tools-manifest.json']=(json.dumps(manifest,indent=2,sort_keys=True)+'\n').encode()
out=D/'build-tools-v2';assert not out.exists();out.mkdir()
for n,b in data.items():(out/n).write_bytes(b)
archive=D/'build-tools-v2.tar.gz';assert not archive.exists()
with tarfile.open(archive,'w:gz')as t:
 for n,b in sorted(data.items()):
  m=tarfile.TarInfo(n);m.size=len(b);m.mode=0o644;m.mtime=0;t.addfile(m,io.BytesIO(b))
with tarfile.open(archive,'r:gz')as t:assert {m.name:t.extractfile(m).read()for m in t}==data
inputs=json.loads((D/'source-inputs.json').read_text());inputs.update(status='CANONICAL_T1_V4_BUILD_V2_TOOLS_PREPARED_NOT_LAUNCHED',
 tools_archive=str(archive),tools_archive_sha256=sha(archive),tools_archive_bytes=archive.stat().st_size,
 build_tools_manifest_sha256=sha(out/'build-tools-manifest.json'),
 remote_tools_directory=inputs['remote_tools_directory']+'-v2',attempt='v2',
 complete_static_libraries=all_libraries,preserved_v1_failure_report_sha256=sha(D/'failed-build-v1/root-analysis.json'))
argv=inputs['cpu_build_argv_prefix_for_root_review'];argv[2]=inputs['remote_tools_directory']+'/build_main_t1_v4_delta.py';argv[argv.index('--tools-manifest-sha256')+1]=inputs['build_tools_manifest_sha256'];argv+=['--attempt','v2']
(D/'source-inputs-v2.json').open('x').write(json.dumps(inputs,indent=2)+'\n')
print(json.dumps(dict(status=inputs['status'],builder_sha256=sha(out/name),manifest_sha256=inputs['build_tools_manifest_sha256'],unchanged_source_manifest=inputs['source_manifest_sha256'],all_nine_library_pins=all_libraries)))
