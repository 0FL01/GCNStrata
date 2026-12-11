#!/usr/bin/env python3
"""NC-only versioned HC canonical/release tooling; no commit, build, SSH or deployment."""
from pathlib import Path
import ast,difflib,hashlib,json,subprocess,sys
A=Path('/home/opencode/ai/strata-mi50-lain/artifacts/ud-loopfast-20261203')
B=A/'t1-pw2-release-preparation-v1'
V=B/'canonical-9b506394674a/build-tools-v2'
T=A/'t1_hc_release_tools_draft_v1_src'
D=A/'t1-hc-release-preparation-v1.draft'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def jb(q):return(json.dumps(q,indent=2,sort_keys=True,ensure_ascii=False)+'\n').encode()
def put(p,q):Path(p).write_bytes(jb(q))
def exact(s,old,new,n=1):
 assert s.count(old)==n,(old[:90],s.count(old),n)
 return s.replace(old,new)
def assignment(s,name,value):
 nodes=[x for x in ast.parse(s).body if isinstance(x,ast.Assign)and any(isinstance(v,ast.Name)and v.id==name for v in x.targets)]
 assert len(nodes)==1,name
 x=nodes[0];lines=s.splitlines(keepends=True)
 rendered='{'+', '.join(repr(v)for v in sorted(value))+'}'if isinstance(value,set)else repr(value)
 return ''.join(lines[:x.lineno-1])+name+' = '+rendered+'\n'+''.join(lines[x.end_lineno:])
def function(s,name,new):
 nodes=[x for x in ast.parse(s).body if isinstance(x,(ast.FunctionDef,ast.AsyncFunctionDef))and x.name==name]
 assert len(nodes)==1,name
 x=nodes[0];lines=s.splitlines(keepends=True)
 return ''.join(lines[:x.lineno-1])+new.strip()+'\n'+''.join(lines[x.end_lineno:])

def main():
 assert not D.exists(), 'Do not overwrite a checkpointed draft; version explicit amendments.'
 donor_pins={
  str(V/'build_main_t1_v4_delta.py'):'0607269240ff204b03bbeb8a1b9297cf874acbccf7dab6c6c86d1faabece9e0f',
  str(V/'release_contract.py'):'d40141130c1d5ff94fcad5d28598c60d02fd65fc852bd7d0b64688a4f582bec5',
  str(V/'prepare_source_t1_v4.py'):'8850cb2ab06e036adc8f27177af0a04c081f232100afe039dfdd1f2692ca8305',
  str(B/'production_common.py'):'5c155b0f9d060f18e46765489f6c0d198793a9f6cd5627f5f0e302e4e15b358f',
  str(B/'verify_selected_t1.py'):'8f48213d281d6a5eb61383e52c341b8513908cce925a80004dd15a47d1282a53',
  str(B/'promote_t1.py'):'be68f13c56ec385a0bcc938791ae33b77e2eae4eda94165f8466327d8966663c',
  str(B/'http_smoke_t1.py'):'cd8b9994623f90048bdc8efc70f17fda8b87192fad7da7e147e66b64ac2f078b',
 }
 for p,h in donor_pins.items():assert sha(p)==h,p
 sys.path.insert(0,str(T));import hc_policy as hp,selected_r1 as r1
 cp={p.name:p.read_text()for p in T.glob('*.py')}
 base_ast=ast.parse((B/'production_common.py').read_text())
 base_env=next(ast.literal_eval(x.value)for x in base_ast.body if isinstance(x,ast.Assign)and any(isinstance(y,ast.Name)and y.id=='ENV'for y in x.targets))
 env=dict(base_env,**hp.HC_ENV_DELTA)
 assert{k:v for k,v in env.items()if base_env.get(k)!=v}==hp.HC_ENV_DELTA
 native=['--serve']+json.loads((A/'t1-hc-short-default-pw2-state-v2/native-args.json').read_text())
 cp['hc_policy.py']+='\nQUALIFIED_NATIVE_ARGS = '+repr(native)+'\n'
 cp['hc_policy.py']=exact(cp['hc_policy.py'],"    require(q.get('default_OFF') is True, 'runtime feature must remain default OFF')", "    require(q.get('qualified_native_args') == QUALIFIED_NATIVE_ARGS, 'native policy differs from tested HC args')\n    require(q.get('default_OFF') is True, 'runtime feature must remain default OFF')")
 build_files=('release_contract.py','prepare_source_hc_v5.py','build_main_hc_v5_delta.py','hc_policy.py','selected_r1.py','README_RU.md','tooling-source-review.json')
 prod_files=('production_common.py','prepare_release_hc.py','verify_selected_hc.py','promote_hc.py','http_smoke_hc.py','hc_policy.py','selected_r1.py','verify_hc_gates.py')
 c=(V/'release_contract.py').read_text()
 c=exact(c,'import tarfile\n','import tarfile\nimport hc_policy as hp\n')
 replacements={
  'EXPECTED_ELF':hp.ELF,'CANDIDATE_SOURCE_SHA':hp.RUNTIME_SOURCES['src/program/generate.cpp'],
  'CANDIDATE_PINS_SHA':'3de6ad9281733a35e95a04ba2b7d489acef3e27208a010661e5dea8d998217b4',
  'CANDIDATE_PATCH_SHA':'11c2dff0ac3c84a7d9169511923b526c127953c293784cdd46ca09fb10d4a4c0',
  'CANDIDATE_BUILD_RECEIPT_SHA':'d152fa3e0a88ac496820f3b5d962205da7e326fdf9392c74d88afb0c61633d44',
  'CANDIDATE_SOURCE_RECEIPT_SHA':'7ebd122b66a6edb10ab8e4103bb783d162db2e3ab966edfe2f446437408ac27e',
  'LIBRARIES':hp.FOUR_LIBRARIES,'TOOL_FILES':build_files,
  'PAYLOAD_NAMES':{'manifest.json','source.diff','base-manifest.json','configure.json','candidate-source-pins.json','candidate.patch','candidate-build-receipt.json','candidate-source-receipt.json','canonical-selection.json','root-proof.json','inherited-r1-root-proof.json'},
 }
 for name,value in replacements.items():c=assignment(c,name,value)
 c=c.replace('Pinned T1 v4 canonical','Pinned T1 HC v5 canonical')
 c=exact(c,'def allowed_change(name):\n    return name == RUNTIME_PATH or name in DOCUMENT_PATHS or name.startswith(CURATED_PREFIX)',
           'def allowed_change(name):\n    return name in hp.RUNTIME_SOURCES or name in DOCUMENT_PATHS or name.startswith(CURATED_PREFIX)')
 c=exact(c,'''    require(RUNTIME_PATH in changed and new[RUNTIME_PATH]["sha256"] == CANDIDATE_SOURCE_SHA,
            "canonical generate.cpp is not the pinned v4 source")
    require(new[RUNTIME_PATH]["mode"] == old[RUNTIME_PATH]["mode"] == "100644",
            "runtime Git mode changed")''','''    for name, digest in hp.RUNTIME_SOURCES.items():
        require(name in changed and new[name]["sha256"] == digest,
                "canonical runtime path is not pinned v5: " + name)
        require(new[name]["mode"] == old[name]["mode"] == "100644", "runtime Git mode changed: " + name)''')
 c=c.replace('canonical-t1-roleview-v4-source-v1','canonical-t1-hc-v5-source-v1')
 c=exact(c,'"candidate-source-receipt.json": CANDIDATE_SOURCE_RECEIPT_SHA,','"candidate-source-receipt.json": CANDIDATE_SOURCE_RECEIPT_SHA,\n        "inherited-r1-root-proof.json": hp.R1_ROOT_PROOF_SHA,')
 c=exact(c,'v4_build','v5_build',3);c=exact(c,'v4_source','v5_source',4)
 c=exact(c,'v5_source["candidate"] == {RUNTIME_PATH: CANDIDATE_SOURCE_SHA}','v5_source["candidate"] == hp.RUNTIME_SOURCES')
 c=exact(c,'''    selected = json.loads(payload["canonical-selection.json"])''','''    require(v5_build["only_prefill_library_changed"] is True and
            v5_build["N4_kernel_object_sha256"] == hp.N4_SHA and
            v5_build["existing_N4_kernel_object_byte_identical"] is True, "N4/HC build provenance mismatch")
    require(hashlib.sha256(payload["root-proof.json"]).hexdigest() == manifest["root_qualification_proof_sha256"],
            "root proof is not bound to this source packet")
    hp.validate_proof(json.loads(payload["root-proof.json"]), PRODUCTION_ENV)
    inherited = json.loads(payload["inherited-r1-root-proof.json"])
    require(inherited["status"] == "STOCK_T1_PW2_RUNTIME_BASELINE_ROOT_VERIFIED" and
            inherited["serving_elf"] == hp.R1_ELF, "wrong inherited R1 runtime proof")
    selected = json.loads(payload["canonical-selection.json"])''')
 c=exact(c,'selected["worktree_bytes_used"] is False and selected["local_main_ref_oid"] == commit,',
           'selected["worktree_bytes_used"] is False and selected["local_main_ref_oid"] == commit and\n            selected["remote_publication_checked_by_this_script"] is True and selected["remote_published_main_oid"] == commit,')
 c+='\nPRODUCTION_ENV = '+repr(env)+'\nPRODUCTION_TOOL_FILES = '+repr(prod_files)+'\n'
 cp['release_contract.py']=c
 s=(V/'prepare_source_t1_v4.py').read_text()
 s=exact(s,'import release_contract as c\n','import release_contract as c\nimport hc_policy as hp\n')
 s=s.replace('t1-roleview-i15-runtime-v4','t1-hc-short-i15-runtime-v5')
 s=exact(s,'"candidate-source-receipt.json": a / "t1-hc-short-i15-runtime-v5-source-receipt.json",',
           '"candidate-source-receipt.json": a / "t1-hc-short-i15-runtime-v5-source-receipt.json",\n        "inherited-r1-root-proof.json": a / "t1-pw2-release-preparation-v1/root-qualification.json",')
 s=exact(s,'"candidate-source-receipt.json": c.CANDIDATE_SOURCE_RECEIPT_SHA,','"candidate-source-receipt.json": c.CANDIDATE_SOURCE_RECEIPT_SHA,\n        "inherited-r1-root-proof.json": hp.R1_ROOT_PROOF_SHA,')
 s=exact(s,'    c.check_sha(a / "t1-hc-short-i15-runtime-v5/src/program/generate.cpp", c.CANDIDATE_SOURCE_SHA)',
           '    for name, digest in hp.RUNTIME_SOURCES.items():\n        c.check_sha(a / "t1-hc-short-i15-runtime-v5" / name, digest)')
 s=exact(s,'source["candidate"] == {c.RUNTIME_PATH: c.CANDIDATE_SOURCE_SHA}','source["candidate"] == hp.RUNTIME_SOURCES')
 s=exact(s,'build["all_existing_libraries_byte_identical"] is True','build["only_prefill_library_changed"] is True and build["existing_N4_kernel_object_byte_identical"] is True and build["N4_kernel_object_sha256"] == hp.N4_SHA')
 s=s.replace('isolated v4','isolated v5').replace('T1_V4','T1_HC_V5')
 s=exact(s,'choices=("refs/remotes/origin/main", "refs/heads/main"))','choices=("refs/remotes/origin/main",))')
 s=exact(s,'    args = parser.parse_args()','    parser.add_argument("--root-proof")\n    parser.add_argument("--root-proof-sha256")\n    args = parser.parse_args()')
 s=exact(s,'c.NC_ARTIFACTS / "t1-pw2-release-preparation-v1"','c.NC_ARTIFACTS / "t1-hc-release-preparation-v1.draft"')
 s=exact(s,'c.require(args.commit is None, "--check-inputs does not select/freeze a canonical commit")',
           'c.require(args.commit is None and args.root_proof is None and args.root_proof_sha256 is None, "--check-inputs does not select/freeze a canonical commit or proof")')
 s=exact(s,'"candidate_source": c.CANDIDATE_SOURCE_SHA','"candidate_sources": hp.RUNTIME_SOURCES')
 s=exact(s,'    commit = args.commit\n','''    commit = args.commit
    c.require(args.root_proof and c.is_digest(args.root_proof_sha256), "explicit completed root proof and hash required")
    proof_path = Path(args.root_proof)
    c.require(proof_path.is_absolute() and proof_path.is_file() and not proof_path.is_symlink(), "root proof path must be regular absolute")
    c.check_sha(proof_path, args.root_proof_sha256)
    hp.validate_proof(c.read(proof_path), c.PRODUCTION_ENV)
''')
 s=exact(s,'''    subprocess.run(["git", "-C", str(c.NC_REPO), "merge-base", "--is-ancestor", c.BASE_COMMIT, commit],''','''    published = git("ls-remote", "--exit-code", "origin", "refs/heads/main").decode().splitlines()
    c.require(published == [commit + "\\trefs/heads/main"], "explicit commit is not the published origin/main")
    subprocess.run(["git", "-C", str(c.NC_REPO), "merge-base", "--is-ancestor", hp.R1_COMMIT, commit], check=True, timeout=30)
    subprocess.run(["git", "-C", str(c.NC_REPO), "merge-base", "--is-ancestor", c.BASE_COMMIT, commit],''')
 s=exact(s,'"remote_publication_checked_by_this_script": False,','"remote_publication_checked_by_this_script": True, "remote_published_main_oid": commit,')
 s=exact(s,'"runtime_changed_paths": [c.RUNTIME_PATH],','"runtime_changed_paths": sorted(hp.RUNTIME_SOURCES),')
 s=exact(s,'    payload["source.diff"] = patch','    payload["root-proof.json"] = proof_path.read_bytes()\n    payload["source.diff"] = patch')
 s=s.replace('canonical-t1-roleview-v4-source-v1','canonical-t1-hc-v5-source-v1').replace('canonical-t1-roleview-v4-build-tools-v1','canonical-t1-hc-v5-build-tools-v1')
 s=exact(s,'"configure_sha256": c.CONFIGURE_SHA, "expected_ELF": c.EXPECTED_ELF,','"root_qualification_proof_sha256": args.root_proof_sha256,\n        "configure_sha256": c.CONFIGURE_SHA, "expected_ELF": c.EXPECTED_ELF,')
 s=s.replace('main-t1-roleview-v4-','main-t1-hc-v5-').replace('t1-canonical-v4-','t1-canonical-hc-v5-')
 s=exact(s,'+ "-tools")','+ "-tools-v1")')
 s=s.replace('build_main_t1_v4_delta.py','build_main_hc_v5_delta.py')
 s=exact(s,'    changed = c.validate_tree_delta(base, entries)', '''    changed = c.validate_tree_delta(base, entries)
    actual_entries = c.entries_by_path(entries)
    for path, pinned in hp.CURATED_SOURCE_PINS.items():
        c.require(path in actual_entries and all(actual_entries[path][k] == v for k,v in pinned.items()),
                  "reviewed large curated blob bytes/mode/hash differ on selected commit: " + path)''')
 s=exact(s,'    c.validate_packet(payload, commit, manifest_digest)', '''    for name,data in payload.items():
        c.require(len(data) <= (256 if name == "source.diff" else 32) * 1024 * 1024,
                  "actual packet member exceeds reviewed bound before freeze: " + name)
    c.validate_packet(payload, commit, manifest_digest)''')
 s=exact(s,'    c.put(out / "source-inputs.json", result)','''    production_data = {name: (D / name).read_bytes() for name in c.PRODUCTION_TOOL_FILES}
    production_manifest = {"schema":"stock-t1-hc-v5-production-tools-v1", "commit":commit,
        "root_qualification_sha256":args.root_proof_sha256,
        "selected_R1_deployed_sha256":"2292131d49b24255022faffd3686c7bab1c49cb2e7d566c30bcc619e7fe98133",
        "files":{name:hashlib.sha256(data).hexdigest() for name,data in sorted(production_data.items())}}
    production_data["production-tools-manifest.json"] = c.json_bytes(production_manifest)
    production_archive = out / ("main-t1-hc-v5-" + commit[:12] + "-production-tools.tar.gz")
    (out / "production-tools").mkdir()
    for name,data in production_data.items(): c.write_bytes(out / "production-tools" / name,data)
    c.deterministic_tar(production_archive,production_data)
    c.require(c.read_flat_tar(production_archive,set(production_data)) == production_data, "production tools readback differs")
    result.update(production_tools_archive=str(production_archive),production_tools_archive_sha256=c.sha(production_archive),
        production_tools_manifest_sha256=hashlib.sha256(production_data["production-tools-manifest.json"]).hexdigest(),
        remote_production_tools_directory=str(c.REMOTE_ROOT / ("t1-hc-production-tools-"+commit[:8]+"-v1")),
        root_qualification_proof_sha256=args.root_proof_sha256,published_origin_main_verified=True,
        selected_R1_binding_required=True,automatic_latest_selection=False)
    c.put(out / "source-inputs.json", result)''')
 cp['prepare_source_hc_v5.py']=s
 b=(V/'build_main_t1_v4_delta.py').read_text()
 b=exact(b,'import release_contract as c\n','import release_contract as c\nimport hc_policy as hp\nimport selected_r1 as r1\n')
 b=assignment(b,'ALL_STATIC_LIBRARIES',hp.ALL_LIBRARIES)
 b=function(b,'verify_root_proof','''def verify_root_proof(path, digest):
    path = Path(path)
    c.require(path.is_absolute() and path.is_file() and not path.is_symlink(), "root proof must be an explicit regular absolute file")
    c.check_sha(path, digest)
    hp.validate_proof(c.read(path), c.PRODUCTION_ENV)
    return path.read_bytes()''')
 b=b.replace('canonical-t1-roleview-v4-build-tools-v1','canonical-t1-hc-v5-build-tools-v1')
 b=b.replace('t1-canonical-v4-','t1-canonical-hc-v5-').replace('"-tools-v2"','"-tools-v1"')
 b=b.replace('main-t1-roleview-v4-','main-t1-hc-v5-').replace('ud-t1-roleview-v4-main-','ud-t1-hc-v5-main-')
 b=b.replace('ud-t1-roleview-i15-runtime-v4-build','ud-t1-hc-short-i15-runtime-v5-build')
 b=exact(b,'    manifest, base_manifest, cfg = c.validate_packet(payload, commit, args.manifest_sha256)',
           '    manifest, base_manifest, cfg = c.validate_packet(payload, commit, args.manifest_sha256)\n    c.require(payload["root-proof.json"] == proof_data and manifest["root_qualification_proof_sha256"] == args.root_proof_sha256, "source/build proof binding mismatch")')
 old=b[b.index('    def observe_production(label):'):b.index('\n    try:\n        # Same nonblocking',b.index('    def observe_production(label):'))]
 b=exact(b,old,'''    def observe_production(label):
        record = r1.verify(build / ("production-" + label + ".json"))
        c.put(build / ("production-" + label + "-container.json"), record)
        return record
''')
 b=exact(b,'''        for name, digest in c.LIBRARIES.items():
            c.check_sha(base_build / name, digest)
            c.check_sha(isolated / name, digest)''','''        for name, digest in hp.BASE_ALL_LIBRARIES.items():
            c.check_sha(base_build / name, digest)
        for name, digest in hp.ALL_LIBRARIES.items():
            c.check_sha(isolated / name, digest)
        c.check_sha(base_build / hp.N4_OBJECT, hp.N4_SHA)
        c.check_sha(isolated / hp.N4_OBJECT, hp.N4_SHA)''')
 b=exact(b,'"runtime_changed_paths": [c.RUNTIME_PATH],','"runtime_changed_paths": sorted(hp.RUNTIME_SOURCES),')
 b=b.replace('t1-v4-canonical-','t1-hc-v5-canonical-')
 b=exact(b,'''        for donor in (base_build, isolated):
            c.require({p.name for p in donor.glob("libstrata_*.a")} == set(ALL_STATIC_LIBRARIES), "donor archive inventory changed")
            c.require({name: c.sha(donor / name) for name in sorted(ALL_STATIC_LIBRARIES)} == ALL_STATIC_LIBRARIES, "donor archive bytes changed")''','''        for donor, expected in ((base_build, hp.BASE_ALL_LIBRARIES), (isolated, hp.ALL_LIBRARIES)):
            c.require({p.name for p in donor.glob("libstrata_*.a")} == set(expected), "donor archive inventory changed")
            c.require({name: c.sha(donor / name) for name in sorted(expected)} == expected, "donor archive bytes changed")
        c.check_sha(build / hp.N4_OBJECT, hp.N4_SHA)
        c.require([n for n in hp.ALL_LIBRARIES if hp.ALL_LIBRARIES[n] != hp.BASE_ALL_LIBRARIES[n]] == ["libstrata_prefill.a"],
                  "only the existing prefill library may differ from I15")''')
 b=b.replace('CANONICAL_T1_V4_CPU_BUILD_BYTE_PARITY_PASS','CANONICAL_T1_HC_V5_CPU_BUILD_BYTE_PARITY_PASS')
 b=b.replace('"isolated_v4_byte_identical": True','"isolated_v5_byte_identical": True')
 b=exact(b,'''            "all_four_libraries_byte_identical_to_I15": True,
            "all_nine_static_libraries_byte_identical_to_I15_and_isolated_v4": True,''','''            "selected_production_ELF": r1.ELF,
            "only_prefill_static_library_differs_from_I15": True,
            "all_nine_static_libraries_byte_identical_to_isolated_v5": True,
            "eight_static_libraries_byte_identical_to_I15": True,
            "N4_kernel_object_sha256": hp.N4_SHA,
            "existing_N4_kernel_object_byte_identical": True,''')
 b=b.replace('T1 v4 CPU build','T1 HC v5 CPU build').replace('pinned I15/v4 inventory','pinned candidate v5 inventory').replace('I15/isolated v4','isolated v5')
 b=exact(b,'# All nine archives are pinned from actual I15, isolated v4 and the failed v1 build.', '# Nine expected archives: I15 inventory with candidate v5 prefill replacement.\n# All nine actual isolated-v5 files are checked before the canonical build starts.')
 cp['build_main_hc_v5_delta.py']=b
 p=(B/'production_common.py').read_text()
 p=exact(p,'import hashlib,json,subprocess\n','import hashlib,json,subprocess\nimport hc_policy as hp\nimport selected_r1 as r1\n')
 for key,value in {'BASE_COMMIT':r1.COMMIT,'BASE_RELEASE':str(r1.RELEASE),'BASE_ELF':r1.ELF,'BASE_COMPOSE':r1.COMPOSE_SHA,'BASE_CONFIG':r1.CONFIG_SHA,'BASE_QUAL':r1.QUAL_SHA,'ELF':hp.ELF,'SOURCE':hp.RUNTIME_SOURCES['src/program/generate.cpp'],'LIBRARIES':hp.FOUR_LIBRARIES,'ENV':env}.items():
  p=assignment(p,key,value)
 p=exact(p,'BASE_RELEASE = '+repr(str(r1.RELEASE)), 'BASE_RELEASE = Path('+repr(str(r1.RELEASE))+')')
 p=function(p,'old_verify','''def verify_previous(out):
 return r1.verify(out)''')
 p+='\nBUILD_BASE_COMMIT = "ef72eed8cf764cc9f1d6b836504dfc3d4ec60c8a"\nBUILD_ASSET_RELEASE = "/home/radneon/strata/releases/gfx906-ud-loopfast-i15-ef72eed8-20261203"\nPRODUCTION_TOOL_FILES = '+repr(prod_files)+'''
def verify_tools(directory,digest,commit,proof_sha256):
 directory=Path(directory);assert sha(directory/'production-tools-manifest.json')==digest
 m=read(directory/'production-tools-manifest.json')
 assert m['schema']=='stock-t1-hc-v5-production-tools-v1'and m['commit']==commit
 assert m['root_qualification_sha256']==proof_sha256 and m['selected_R1_deployed_sha256']==r1.DEPLOYED_SHA
 assert set(m['files'])==set(PRODUCTION_TOOL_FILES)
 for name,value in m['files'].items():
  assert '/'not in name and not(directory/name).is_symlink()and sha(directory/name)==value,name
 return m
'''
 cp['production_common.py']=p
 v=(B/'verify_selected_t1.py').read_text()
 v=exact(v,'import production_common as c\n','import production_common as c\nimport hc_policy as hp\n')
 v=v.replace('STOCK_T1_RELEASE_PREPARED_NOT_SELECTED','STOCK_T1_HC_RELEASE_PREPARED_NOT_SELECTED')
 v=exact(v," assert q['configured_capacity']==393216 and q['working_context_qualified']==262144", " assert q['configured_capacity']==393216 and q['working_context_qualified']==262144\n assert q['runtime_sources']==hp.RUNTIME_SOURCES and q['N4_kernel_object_sha256']==hp.N4_SHA\n assert q['HC_default_OFF']is True and q['HC_production_opt_in']==hp.HC_ENV_DELTA\n assert q['base_elf']==hp.R1_ELF and q['inherited_R1_qualification_sha256']==hp.R1_QUALIFICATION_SHA")
 v=exact(v,"'HC_N4_SHORT_PREPARE ',",'')
 marker=" code='''import json,os,urllib.request,urllib.error"
 addition=''' short=re.findall(r'(?m)^HC_N4_SHORT_PREPARE owner=(\\d+) enabled=1 supported=1 shadow=0 requested_device_bytes=0 scratch=call_scoped_lo min_t=1 max_t=512 direct=1$',log)
 assert short==['0','1','2','3'],short
 prepared=re.findall(r'(?m)^HC_N4_T1_PREPARE owner=(\\d+) layers=([0-9:]+) tmax=4096 requested_device_bytes=0 scratch=call_scoped_lo all_owner_drain=1$',log)
 assert prepared==[('0','0:10'),('1','10:23'),('2','23:36'),('3','36:48')],prepared
 assert 'HC_N4_ALLOC'not in log and 'HC_N4_SHADOW'not in log
'''
 v=exact(v,marker,addition+marker)
 v=v.replace('ACTUAL_SELECTED_STOCK_T1_IDENTITY_PASS','ACTUAL_SELECTED_STOCK_T1_HC_IDENTITY_PASS')
 cp['verify_selected_hc.py']=v
 smoke=(B/'http_smoke_t1.py').read_text()
 smoke=exact(smoke,"assert '--loop-adapter' not in cfg['args']", "assert '--loop-adapter' not in cfg['args']\nassert all(cfg['env'].get(k)=='1'for k in('STRATA_HC_BF16_N4_SHORT','STRATA_HC_BF16_N4_DIRECT_SHORT','STRATA_UD_T1_HC_N4_SHORT'))\nassert cfg['env']['STRATA_KNOWN_PP4']=='0'and 'STRATA_HC_BF16_N4_SHADOW'not in cfg['env']")
 cp['http_smoke_hc.py']=smoke
 promo=(B/'promote_t1.py').read_text()
 promo=promo.replace('automatic I15 recovery','automatic selected T1R1 recovery').replace('stock-t1-v4-production-tools-v1','stock-t1-hc-v5-production-tools-v1')
 promo=promo.replace('STOCK_T1_RELEASE_PREPARED_NOT_SELECTED','STOCK_T1_HC_RELEASE_PREPARED_NOT_SELECTED').replace('inherited_I15_qualification_sha256','inherited_R1_qualification_sha256')
 promo=promo.replace('verify_selected_t1.py','verify_selected_hc.py').replace('http_smoke_t1.py','http_smoke_hc.py')
 promo=promo.replace('c.old_verify(','c.verify_previous(').replace('QUALIFIED_I15_RESTORED','QUALIFIED_STOCK_T1_R1_RESTORED')
 promo=promo.replace('selected I15 compose','selected T1R1 compose')
 promo=exact(promo," assert q['base_elf']==c.BASE_ELF and q['base_compose_sha256']==c.BASE_COMPOSE", " c.verify_tools(D,v.tools_manifest_sha256,q['commit'],q['qualification_bundle_sha256'])\n assert q['base_elf']==c.BASE_ELF and q['base_compose_sha256']==c.BASE_COMPOSE")
 promo=promo.replace("'QUALIFIED_STOCK_T1_SELECTED'","'QUALIFIED_STOCK_T1_HC_SELECTED'")
 cp['promote_hc.py']=promo
 review=dict(status='NC_HC_CANONICAL_AND_RELEASE_TOOLING_DRAFT',draft=True,frozen=False,
  donor_files=donor_pins,canonical_source_base='ef72eed8cf764cc9f1d6b836504dfc3d4ec60c8a',
  selected_rollback_commit=r1.COMMIT,selected_rollback_ELF=r1.ELF,selected_deployed_sha256=r1.DEPLOYED_SHA,
  candidate_ELF=hp.ELF,candidate_runtime_sources=hp.RUNTIME_SOURCES,all_nine_candidate_libraries=hp.ALL_LIBRARIES,
  only_prefill_archive_may_differ=True,N4_object_sha256=hp.N4_SHA,
  original_full_tree_modes_paths_hashes_and_configure_algorithms_unchanged=True,
  source_requires_explicit_published_origin_main_commit=True,source_requires_completed_HC_root_proof=True,
  selected_before_after_and_recovery='strict T1R1; no automatic I15 fallback',
  CPU_container_resources_unchanged=True,GPU_devices_passed=False,
  production_env_delta=hp.HC_ENV_DELTA,completed_HC_HTTP_analysis_sha256=hp.HELDOUT_ANALYSIS_SHA,
  reviewed_large_curated_source_pins=hp.CURATED_SOURCE_PINS,
  existing_strict_ABBA_failure_preserved=True,P1_profile_quality_not_HC_selection_gate=True,
  no_runtime_or_G_changes=True,build_started=False,production_prepared=False,production_selected=False)
 cp['tooling-source-review.json']=jb(review).decode()
 cp['README_RU.md']='''# HC R2 canonical CPU build и release tooling — draft

Этот каталог содержит inspectable scripts. Он не выбирает будущий commit и не подставляет незавершённый root proof. Сейчас доступны только prepare_source_hc_v5.py --check-inputs и host проверки; source archive появится исключительно после явного опубликованного commit и полного HC proof.

Три identity разделены: canonical source/build donor ef72/de30; текущий selected rollback T1R1 9b506394/404b; HC candidate v5/322c. I15 не является автоматическим recovery target. selected_r1.py перед/после CPU build и перед подготовкой/выкладкой проверяет exact deployed2292, qualification/config/compose, все5 frozen R1 tools, sole strata-api, authenticated idle API, actual procELF/PID/env/args и healthy container. Смена выбранного production приведёт к отказу; latest не подхватывается.

## После root review и опубликованного commit

1. NC: python3 -B prepare_source_hc_v5.py --commit <published40> --root-proof <absolute completed root JSON> --root-proof-sha256 <SHA256>. Read-only ls-remote проверяет actual origin/main; local origin/main должен совпасть. Worktree bytes не используются. Сохраняются все canonical paths/modes/sizes/hashes, committed attributes и git blob identity. Разрешены только3 pinned runtime paths, прежние goal/docs и существующий curated prefix.
2. Source-inputs receipt даёт exact archive/tool SHA и remote paths. Root отдельно stage/run CPU builder после recovery текущего lease, под прежним nonblocking gpu.lock. Контейнер network none,4CPU/10GiB,noGPU devices; recipe I15 unchanged. All9 archives строго проверяются у I15 donor, isolatedv5 и canonical output: PF5cf…, остальные8 I15. Реальный N4 object1918… проверяется на всех3buildtrees. Source read-only parity и production before/after должны совпасть. Failed preflight создаёт только новый diagnostic builddir, не source/delta.
3. Source preparer выдаёт отдельный production-tools archive. Root: prepare_release_hc.py --commit ... --proof ... --proof-sha256 ... --build-receipt ... --build-receipt-sha256 ... --tools-manifest-sha256 ... --release-date <YYYYMMDD>. Это immutable R2 release/config/compose, без selection. Старый R1 assets/profile/aliases/server/frontend/sampling/reserves остаются; env delta ровно3 HC flags1. Default в runtime OFF.
4. Отдельный root-reviewed promote_hc.py сохраняет R1 rollback compose, ждёт idle/STOP/drain/KFD, выбирает R2 и проверяет actual HC4owner preparation, exact native/Python identity/authenticated smoke. При неудаче восстанавливает T1R1. Это действие сейчас не выполнялось.

root-proof-contract.json описывает точные поля HC proof; настоящего proof здесь нет. Shadow/cleanABBA/state и completed HTTP root analysis ebbfb86e pinned. HCclean strict FAIL20asyncwork differences остаётся исходным FAIL, scoped logical replay хранится отдельно. P1 нового profile — отдельная numerical policy; исходный combined FAIL сохраняется и не становится HC rollback/selection.

Размер 32 MiB ограничивает flat source-packet members, а curated Git blobs входят в source.diff с bound 256 MiB. Для canonical longPP receipts.tar.gz закреплены exact path, SHA256 и 42,337,035 bytes; preparer проверяет их на explicit published commit. Actual packet sizes проверяются до создания output directory; никакого общего увеличения лимитов нет.

Никакие GPU/MI50/HTTP/build/commit/push/production операции preparer draft не запускает. Родитель лично проверяет diff и host receipt до canonical freeze/launch.
'''
 for name,text in cp.items():
  if name.endswith('.py'):ast.parse(text,filename=name)
 assert 'all_four_libraries_byte_identical_to_I15'not in cp['build_main_hc_v5_delta.py']
 assert 'i15-release-tools/verify_selected_i15'not in cp['build_main_hc_v5_delta.py']
 assert 'QUALIFIED_I15_RESTORED'not in cp['promote_hc.py']
 assert all(cp[name].count('if __name__')==1 for name in ('prepare_source_hc_v5.py','build_main_hc_v5_delta.py','prepare_release_hc.py','promote_hc.py','verify_selected_hc.py'))
 D.mkdir();(D/'donor-diff').mkdir()
 for name,text in cp.items():(D/name).write_text(text)
 mapping={'release_contract.py':V/'release_contract.py','prepare_source_hc_v5.py':V/'prepare_source_t1_v4.py',
          'build_main_hc_v5_delta.py':V/'build_main_t1_v4_delta.py','production_common.py':B/'production_common.py',
          'verify_selected_hc.py':B/'verify_selected_t1.py','http_smoke_hc.py':B/'http_smoke_t1.py','promote_hc.py':B/'promote_t1.py'}
 for name,p in mapping.items():
  diff=''.join(difflib.unified_diff(p.read_text().splitlines(keepends=True),cp[name].splitlines(keepends=True),fromfile=str(p),tofile=name))
  (D/'donor-diff'/(name+'.patch')).write_text(diff)
 contract=dict(status='SCHEMA_ONLY_NOT_A_QUALIFICATION_PROOF',required_status=hp.ROOT_STATUS,
  serving_elf=hp.ELF,base_elf=hp.R1_ELF,build_base_elf=hp.BUILD_BASE_ELF,candidate_sources=hp.RUNTIME_SOURCES,
  inherited_R1_root_proof_sha256=hp.R1_ROOT_PROOF_SHA,inherited_R1_qualification_sha256=hp.R1_QUALIFICATION_SHA,
  qualified_runtime_flags=env,qualified_native_args=native,root_gate_decisions=hp.DECISIONS,
  required_known_analysis=hp.KNOWN_ANALYSIS,pending_heldout_status=hp.HELDOUT_STATUS,
  completed_heldout_analysis_sha256=hp.HELDOUT_ANALYSIS_SHA,reviewed_large_curated_source_pins=hp.CURATED_SOURCE_PINS,
  production_decision_scope='same-policy stock T1 HC short runtime update',
  gate_entry_fields=['manifest_sha256','run','raw_files','expected_exit','preserved_failure'],
  future_commit=None,build_started=False,production_promoted=False)
 put(D/'root-proof-contract.json',contract)
 put(D/'donor-files.json',donor_pins)
 output=subprocess.check_output([sys.executable,'-B',str(D/'prepare_source_hc_v5.py'),'--check-inputs'],cwd=D,text=True,timeout=60)
 checked=json.loads(output);assert checked['source_bundle_created']is False
 put(D/'pinned-input-check.json',checked)
 files={str(p.relative_to(D)):sha(p)for p in sorted(D.rglob('*'))if p.is_file()and '__pycache__'not in p.parts}
 put(D/'draft-manifest.json',dict(schema='t1-hc-canonical-release-draft-v1',draft=True,frozen=False,files=files))
 result=dict(name=D.name,path=str(D),draft_manifest_sha256=sha(D/'draft-manifest.json'),
             source_preparer_sha256=sha(D/'prepare_source_hc_v5.py'),builder_sha256=sha(D/'build_main_hc_v5_delta.py'),
             production_preparer_sha256=sha(D/'prepare_release_hc.py'),preparer_sha256=sha(__file__),
             proof_contract_sha256=sha(D/'root-proof-contract.json'),pinned_inputs_checked=True,
             CPU_build_started=False,GPU_started=False,production_prepared=False,production_selected=False)
 put(A/'t1-hc-release-preparation-v1-draft-receipt.json',result)
 print(json.dumps(result,sort_keys=True))

if __name__=='__main__':main()



