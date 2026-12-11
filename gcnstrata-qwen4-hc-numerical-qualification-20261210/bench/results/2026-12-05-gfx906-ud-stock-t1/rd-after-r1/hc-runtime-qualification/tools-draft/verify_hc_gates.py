"""Read-only validation of the four original HC packets and preserved outcomes."""
from pathlib import Path
import json
import production_common as c
import hc_policy as hp
import selected_r1 as r1


def safe_rel(value):
    p=Path(value)
    assert isinstance(value,str) and value and not p.is_absolute() and '..'not in p.parts
    assert p.as_posix()==value and not any(x in value for x in ('\x00','\n','\r'))
    return p


def validate(q):
    result={}
    for name,g in q['gates'].items():
        h=c.ROOT/name
        assert c.sha(h/'manifest.json')==g['manifest_sha256']
        manifest=c.read(h/'manifest.json')
        for rel,digest in manifest['files'].items():assert c.sha(h/safe_rel(rel))==digest,rel
        run=Path((h/'last-run').read_text().strip())
        assert run.parent==c.LAB and str(run)==g['run']
        assert type(g['expected_exit'])is int and g['expected_exit']in(0,1)
        assert all((h/n).read_text().strip()==str(g['expected_exit'])for n in ('job.exit','lease.exit'))
        assert isinstance(g['raw_files'],dict)and g['raw_files']
        # Exact raw inventory prevents a partial report from concealing later failures.
        actual={p.relative_to(run).as_posix()for p in run.rglob('*')if p.is_file()}
        assert actual==set(g['raw_files']),name
        for rel,digest in g['raw_files'].items():assert c.sha(run/safe_rel(rel))==digest,rel
        if name=='t1-hc-short-state-v1':
            assert g['expected_exit']==0 and g.get('preserved_failure')is None
            assert not (run/'failure.json').exists()
            assert c.read(run/'summary.json')['status']=='T1_HC_SHORT_SHADOW_STATE_PASS'
            assert hp.BUILD_BASE_ELF in (run/'restored').read_text()
            assert 'Authenticated text smoke passed'in(run/'restore.log').read_text()
            recovery='historical I15 at the time of this serial shadow run; not an R2 rollback target'
        else:
            recovered=c.read(run/'lease-restored-under-lock.json')
            assert recovered['status']=='ACTUAL_SELECTED_STOCK_T1_IDENTITY_PASS'
            assert recovered['actual_elf']==r1.ELF and recovered['release']==str(r1.RELEASE)
            assert recovered['compose_sha256']==r1.COMPOSE_SHA and recovered['qualification_sha256']==r1.QUAL_SHA
            assert recovered['config_sha256']==r1.CONFIG_SHA
            assert recovered['authenticated_health']['authenticated']is True
            assert recovered['authenticated_health']['busy']is False and recovered['authenticated_health']['queued']==0
            recovery='selected stock T1R1 restored and authenticated'
        if name=='t1-hc-short-pw2-abba-v2':
            assert g['expected_exit']==1
            f=c.read(run/'failure.json');saved=g['preserved_failure']
            assert f['error']==saved['error']and saved['required_trace_text']in f['traceback']
            assert saved['scope']=='strict asynchronous work-counter assertion'
            assert q['analysis']['abba']['core_signatures_all_four_exact']is True
            assert len(q['analysis']['abba']['original_strict_mismatches'])==20
        elif name=='t1-hc-short-default-pw2-state-v2':
            assert g['expected_exit']==0 and g.get('preserved_failure')is None
            assert not(run/'failure.json').exists()
            assert c.read(run/'summary.json')['status']=='T1_HC_DEFAULT_PW2_STATE_FUNCTIONAL_PASS'
        elif name==hp.HELDOUT_GATE:
            assert not(run/'failure.json').exists(),'a new wrapper/runtime exception is not pre-approved'
            outcome=c.read(run/'summary.json')
            assert outcome['arms']==['C0','N1','P1']and outcome['HC_OFF_ON_logical_application_exact']is True
            assert outcome['classification']=='checkpoint'and outcome['P1_numerical_placement_policy']is True
            arms=outcome['results'];assert [v['arm']for v in arms]==['C0','N1','P1']
            assert all(v['all_passed']is True for v in arms[:2])
            assert all([(t['task_id'],t['status'])for t in v['tasks']]==[
                ('save-retry-liveness','passed'),('logit-bias-cache-identity','passed')]for v in arms[:2])
            assert g['expected_exit']==int(not outcome['all_frozen_task_tests_passed'])
            if g['expected_exit']:
                saved=g['preserved_failure'];assert saved['scope']=='separate P1 numerical placement task outcome'
                assert outcome['status']=='HC_PROFILE_HELDOUT_GATE_FAIL'and arms[2]['all_passed']is False
                assert saved['P1_tasks']==arms[2]['tasks']
            else:
                assert g.get('preserved_failure')is None
                assert outcome['status']=='HC_PROFILE_HELDOUT_FROZEN_TESTS_AND_HC_EXACT_PASS'
        result[name]=dict(run=str(run),expected_exit=g['expected_exit'],manifest_sha256=g['manifest_sha256'],
                          raw_files=len(g['raw_files']),preserved_failure=g.get('preserved_failure'),recovery_scope=recovery)
    return result
