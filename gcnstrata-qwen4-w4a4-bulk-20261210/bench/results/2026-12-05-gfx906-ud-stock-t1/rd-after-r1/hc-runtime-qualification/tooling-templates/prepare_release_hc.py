#!/usr/bin/env python3
"""Root-launched immutable HC R2 preparation. Does not select/restart production."""
from pathlib import Path
import argparse,copy,fcntl,json,os,re,shutil,subprocess,sys
import production_common as c
import hc_policy as hp
import selected_r1 as r1
import verify_hc_gates
D=Path(__file__).resolve().parent


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    for k in ('commit','proof','proof-sha256','build-receipt','build-receipt-sha256','tools-manifest-sha256','release-date'):
        ap.add_argument('--'+k,required=True)
    v=ap.parse_args()
    assert not sys.flags.optimize and os.uname().nodename.split('.')[0]=='amude'
    assert re.fullmatch('[0-9a-f]{40}',v.commit)and v.commit not in (hp.R1_COMMIT,c.BUILD_BASE_COMMIT)
    assert re.fullmatch('[0-9]{8}',v.release_date)
    c.verify_tools(D,v.tools_manifest_sha256,v.commit,v.proof_sha256)
    proof=Path(v.proof);build_receipt=Path(v.build_receipt)
    assert proof.is_absolute()and proof.is_file()and not proof.is_symlink()
    assert build_receipt.is_absolute()and build_receipt.is_file()and not build_receipt.is_symlink()
    assert c.sha(proof)==v.proof_sha256 and c.sha(build_receipt)==v.build_receipt_sha256
    q=hp.validate_proof(c.read(proof),c.ENV);b=c.read(build_receipt)
    B=build_receipt.parent;S=Path(b['source_directory']);delta=Path(b['delta_directory'])
    assert B.parent==c.LAB and S.parent==delta.parent==c.ROOT
    assert b['status']=='CANONICAL_T1_HC_V5_CPU_BUILD_BYTE_PARITY_PASS'
    assert b['commit']==v.commit and b['ELF']==c.ELF and b['base_ELF']==hp.BUILD_BASE_ELF
    assert b['selected_production_ELF']==r1.ELF and b['root_proof_sha256']==v.proof_sha256
    assert b['isolated_v5_byte_identical']is True and b['only_prefill_static_library_differs_from_I15']is True
    assert b['libraries']==c.LIBRARIES and b['complete_static_libraries']==hp.ALL_LIBRARIES
    assert b['N4_kernel_object_sha256']==hp.N4_SHA and b['existing_N4_kernel_object_byte_identical']is True
    assert not b['GPU_devices_passed']and not b['production_promoted']and not b['production_mutated']
    assert(B/'build.exit').read_text().strip()=='0'
    assert c.sha(B/'root-proof.json')==v.proof_sha256
    assert c.sha(delta/'inherited-r1-root-proof.json')==hp.R1_ROOT_PROOF_SHA
    assert c.sha(B/'source-receipt.json')==b['source_receipt_sha256']
    sr=c.read(B/'source-receipt.json')
    assert sr['commit']==v.commit and sr['image']==c.IMAGE and sr['runtime_changed_paths']==sorted(hp.RUNTIME_SOURCES)
    assert c.sha(B/'source-tree-parity.json')==b['source_tree_sha256']
    assert c.read(B/'source-tree-parity.json')['all_files_identical_to_canonical_git_archive']is True
    assert{p.name for p in B.glob('libstrata_*.a')}==set(hp.ALL_LIBRARIES)
    for name,digest in {'strata':c.ELF,**hp.ALL_LIBRARIES,hp.N4_OBJECT:hp.N4_SHA}.items():assert c.sha(B/name)==digest,name
    for name,digest in hp.RUNTIME_SOURCES.items():assert c.sha(S/name)==digest,name
    assert c.sha(S/'serve/server.py')==c.SERVER and c.sha(S/'serve/frontend.py')==c.FRONTEND
    name='gfx906-ud31-stock-t1-hc-r2-'+v.commit[:8]+'-'+v.release_date
    release=c.PROD/'releases'/name
    config=c.PROD/'configs'/('qwen38-ud31-stock-t1-hc-'+v.commit[:8]+'-'+v.release_date+'.json')
    compose=c.ROOT/('qualified-compose-stock-t1-hc-'+v.commit[:8]+'.yaml')
    receipt=c.ROOT/('prepare-stock-t1-hc-'+v.commit[:8]+'-v1')
    assert not any(p.exists()or p.is_symlink()for p in (release,config,compose,receipt))
    with Path('/home/radneon/strata-rd/gpu.lock').open('rb')as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        receipt.mkdir();before=r1.verify(receipt/'before-identity.json')
        assert c.sha(c.PROD/'compose.yaml')==r1.COMPOSE_SHA
        inherited=c.read(r1.RELEASE/'qualification.json');original=c.read(r1.CONFIG)
        assert inherited['commit']==r1.COMMIT and inherited['elf']==r1.ELF
        for asset,digest in [('strata',r1.ELF),('server.py',c.SERVER),('frontend.py',c.FRONTEND)]:assert c.sha(r1.RELEASE/asset)==digest
        for key in ('server','frontend'):assert c.sha(c.PROD/'serve'/(key+'.py'))==inherited['host_'+key+'_source_sha256']
        gates=verify_hc_gates.validate(q)
        for directory in (r1.RELEASE,r1.RELEASE/'pack'):
            subprocess.run(['sha256sum','-c','SHA256SUMS'],cwd=directory,check=True,stdout=subprocess.DEVNULL,timeout=300)
        prefix='/src/releases/'+name;cfg=copy.deepcopy(original)
        native=q['qualified_native_args'];assert native==hp.QUALIFIED_NATIVE_ARGS
        cfg['args']=[x.replace(c.BUILD_ASSET_RELEASE,prefix)for x in native[1:]]
        cfg.update(exe='/qualified-strata',tokenizer=prefix+'/pack/tokenizer',model_name=c.MODEL,env=dict(c.ENV),backend='hip',idle_unload_s=0)
        c.validate_config(cfg,release)
        assert not any(k in cfg for k in ('slot_save_path','slot-save-path','session_restore','restore_session'))
        for key,value in original.items():
            if key not in ('args','tokenizer','env'):assert cfg[key]==value,key
        assert {k:v for k,v in cfg['env'].items()if original['env'].get(k)!=v}==hp.HC_ENV_DELTA
        assert set(original['env'])<=set(cfg['env'])
        text=(c.PROD/'compose.yaml').read_text();assert text.count(r1.CONFIG.name)==1
        text=text.replace(r1.CONFIG.name,config.name)
        for asset,target in [('strata','/qualified-strata'),('server.py','/src/serve/server.py'),('frontend.py','/src/serve/frontend.py')]:
            old=str(r1.RELEASE/asset)+':'+target+':ro';assert text.count(old)==1
            text=text.replace(old,str(release/asset)+':'+target+':ro')
        assert '--slot-save-path'not in text and '--restore'not in text
        release.mkdir();shutil.copy2(B/'strata',release/'strata')
        for asset in ('server.py','frontend.py'):shutil.copy2(S/'serve'/asset,release/asset)
        for asset in ('pack','native-view','expert-profile.bin'):
            (release/asset).symlink_to(Path('..')/r1.RELEASE.name/asset,target_is_directory=(r1.RELEASE/asset).is_dir())
        (release/'SOURCE_COMMIT').open('x').write(v.commit+'\n')
        c.put(config,cfg);compose.open('x').write(text);shutil.copymode(c.PROD/'compose.yaml',compose)
        subprocess.run(['docker','compose','--env-file','/home/radneon/llama/.env','--project-directory',str(c.PROD),'-p','strata','-f',str(compose),'config','-q'],cwd=c.PROD,check=True,timeout=30)
        prepared=dict(status='STOCK_T1_HC_RELEASE_PREPARED_NOT_SELECTED',commit=v.commit,tree=b['tree'],elf=c.ELF,
          base_elf=r1.ELF,build_base_elf=hp.BUILD_BASE_ELF,base_commit=r1.COMMIT,
          config=str(config),config_sha256=c.sha(config),candidate_compose=str(compose),candidate_compose_sha256=c.sha(compose),
          model=c.MODEL,aliases=cfg['aliases'],logical_layers=48,owners=4,loop_adapter=False,loop_passes=1,mtp_width=2,
          configured_capacity=393216,working_context_qualified=262144,physical_expert_slots=[4271,4026,4098,3549],
          image=c.IMAGE,build_receipt=str(build_receipt),build_receipt_sha256=v.build_receipt_sha256,
          source_receipt_sha256=b['source_receipt_sha256'],qualification_bundle_sha256=v.proof_sha256,
          runtime_sources=dict(hp.RUNTIME_SOURCES),server_source_sha256=c.SERVER,frontend_source_sha256=c.FRONTEND,
          host_server_source_sha256=inherited['host_server_source_sha256'],host_frontend_source_sha256=inherited['host_frontend_source_sha256'],
          host_server_unchanged=True,host_frontend_unchanged=True,static_libraries=c.LIBRARIES,
          all_static_libraries=hp.ALL_LIBRARIES,N4_kernel_object_sha256=hp.N4_SHA,
          inherited_assets_from=str(r1.RELEASE),inherited_R1_qualification_sha256=r1.QUAL_SHA,
          inherited_R1_root_proof_sha256=hp.R1_ROOT_PROOF_SHA,selected_R1_deployed_sha256=r1.DEPLOYED_SHA,
          base_compose_sha256=r1.COMPOSE_SHA,base_config_sha256=r1.CONFIG_SHA,
          original_UD_weights_HC194_BF16_INT8_KV_native_MTP=True,reserves_mib=[1600,2300],
          HC_default_OFF=True,HC_production_opt_in=dict(hp.HC_ENV_DELTA),
          T2_conversation_snapshots_imported=False,new_process_and_empty_T1_conversation_cache=True,
          full_393216_test=False,full_expert_residency=False,sustained_256K_decode_claim=False,
          analysis=q['analysis'],production_decision=q['production_decision'],gates=gates,
          selection_unchanged=c.sha(c.PROD/'compose.yaml')==r1.COMPOSE_SHA)
        assert prepared['selection_unchanged'];c.put(release/'qualification.json',prepared)
        files=[release/n for n in ('strata','server.py','frontend.py','SOURCE_COMMIT','expert-profile.bin','pack/SHA256SUMS','qualification.json')]+[config,compose]
        (release/'SHA256SUMS').open('x').write(''.join(c.sha(p)+'  '+str(p)+'\n'for p in files))
        after=r1.verify(receipt/'after-identity.json');assert before==after
        out=dict(status=prepared['status'],release=str(release),qualification_sha256=c.sha(release/'qualification.json'),
                 config_sha256=c.sha(config),candidate_compose_sha256=c.sha(compose),selection_unchanged=True,
                 rollback_selected_T1R1=True,production_mutated=False,
                 before_identity_sha256=c.sha(receipt/'before-identity.json'),after_identity_sha256=c.sha(receipt/'after-identity.json'))
        c.put(receipt/'prepared.json',out);print(json.dumps(out,indent=2))


if __name__=='__main__':main()
