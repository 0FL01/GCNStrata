import copy
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock
sys.path.insert(0,str(Path(__file__).resolve().parent))
import promote_decode as p


class AdmissionTest(unittest.TestCase):
    def fixture(self):
        identity={'source_commit':'a'*40,'elf_sha256':'b'*64,'config_sha256':'c'*64}
        plan={'identity':identity,'thresholds':{'max_ttcr_ratio':1.05,'min_replay_gain':1.10,'min_installed_tg_ratio':.95}}
        def qualified(mode,status):
            return {'status':status,'production_selected':False,'identity':{'mode':mode,'plan':{'candidate':identity}},'arms':[]}
        state=qualified('state','TARGET_STATE_AND_ROLLBACK_PASS');state.update(arms=[{'arm':x} for x in ['reference','candidate','forced-reject']],hot_scope='target continuation')
        def paired(mode,status,cases):
            r=qualified(mode,status);rows={}
            for name,n,generated in cases:
                rows[name]={'input_sha256':'d'*64,'output_sha256':'e'*64,'generated':generated,'n':n,'read_n':n,'reused':0,'tail':{'experts_streamed':'0'},'pp_ms':100,'pp_tps':1000*n/100}
            r['arms']=[{'arm':'reference','rows':copy.deepcopy(rows),'checks':{}},{'arm':'candidate','rows':copy.deepcopy(rows),'checks':{name:{'output_ids_equal':True} for name in rows}}];return r
        clean={'status':'PASS_NATIVE_DIAGNOSTIC','identity':{'mode':'clean','screen_cap':None,'source_commit':identity['source_commit'],'elf_sha256':identity['elf_sha256'],'runtime_config_sha256':identity['config_sha256'],'indices':list(range(28))},'metrics':{'requests':28,'generated':12993}}
        return plan,{'state':state,'performance':paired('performance','CLEAN_PERFORMANCE_PASS',[('pp64k/0',65536,32),('pp64k/1',65536,32)]),'capacity':paired('capacity','CLEAN_CAPACITY_PASS',[('capacity/349000',349000,16)]),'clean':clean}
    def test_native_gate_accepts_exact_bound_work(self):
        plan,r=self.fixture();self.assertEqual(p.compare_native(plan,r)['state_status'],'TARGET_STATE_AND_ROLLBACK_PASS')
    def test_wrong_source_and_missing_forced_arm_rejected(self):
        for key in ['source','forced','screen','output','stream','prefill','capacity']:
            plan,r=self.fixture()
            if key=='source':plan=copy.deepcopy(plan);plan['identity']['source_commit']='f'*40
            if key=='forced':r['state']['arms'].pop()
            if key=='screen':r['clean']['identity']['screen_cap']=128
            if key=='output':r['performance']['arms'][1]['rows']['pp64k/0']['output_sha256']='f'*64
            if key=='stream':r['capacity']['arms'][1]['rows']['capacity/349000']['tail']['experts_streamed']='1'
            if key=='prefill':r['performance']['arms'][1]['rows']['pp64k/0']['pp_ms']=110
            if key=='capacity':r['capacity']['arms'][1]['rows']['capacity/349000']['generated']=15
            with self.subTest(key=key),self.assertRaises(RuntimeError):p.compare_native(plan,r)
    def test_unreviewed_thresholds_rejected(self):
        plan,_=self.fixture()
        for key in plan['thresholds']:
            p.p_ratio(plan,key)
            bad=copy.deepcopy(plan);bad['thresholds'][key]=.5
            with self.assertRaises(RuntimeError):p.p_ratio(bad,key)


    def test_kernel_native_gate_requires_selected_eight_to_eight_identity(self):
        import agentops_kernel_policy as k
        plan,receipts=self.fixture()
        old={'source_commit':'d'*40,'elf_sha256':'e'*64,'config_sha256':'f'*64}
        plan.update(kind=k.PRODUCTION_KIND,kernel_transition={'kind':k.PROFILE,'environment_delta':dict(k.DELTA)},
                    before={'source_commit':old['source_commit'],'binary':{'sha256':old['elf_sha256']},'config':{'sha256':old['config_sha256']}})
        for name in ('state','performance','capacity'):
            native=receipts[name]['identity']['plan']
            native.update(schema=k.NATIVE_SCHEMA,kernel_transition=copy.deepcopy(plan['kernel_transition']),
                          reference=dict(old,spec=8,drafter='dflash2'),candidate=dict(plan['identity'],spec=8,drafter='dflash2'))
        self.assertEqual(p.compare_native(plan,receipts)['state_status'],'TARGET_STATE_AND_ROLLBACK_PASS')
        for field,value in (('source_commit','0'*40),('config_sha256','0'*64),('spec',4),('drafter','mtp')):
            bad=copy.deepcopy(receipts);bad['state']['identity']['plan']['reference'][field]=value
            with self.subTest(field=field),self.assertRaises(RuntimeError):p.compare_native(plan,bad)
        bad=copy.deepcopy(receipts);bad['performance']['identity']['plan']['kernel_transition']['environment_delta']['STRATA_Q4_HC_DIRECT']='1'
        with self.assertRaises(RuntimeError):p.compare_native(plan,bad)



class RecoveryTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.prod = Path(tmp.name).resolve()/'strata'
        self.prod.mkdir()
        self.selected = self.prod/'compose.yaml'
        self.selected.write_bytes(b'original e12 compose\n')
        self.original = self.selected.read_bytes()
        self.candidate = b'candidate compose\n'
        self.backup = self.prod/'compose.before-tested.yaml'
        before = {'project_directory':str(self.prod), 'compose':self.item(self.selected)}
        for key, name in [('controller','stratactl'),('config','e12.json'),('binary','e12-strata')]:
            path = self.prod/name
            path.write_bytes(key.encode())
            before[key] = self.item(path)
        pack = self.prod/'parent-pack.gguf'; pack.write_bytes(b'parent pack')
        self.proof = self.prod/'candidate-witness.json'; self.proof.write_bytes(b'candidate witness')
        self.plan = {'before':before, 'destinations':{'backup':str(self.backup)},
                     'before_mounts':{'/pack.gguf':[str(pack),False]},
                     'external_pins':[self.item(self.proof),self.item(pack)]}
        p.rollback_backup(self.plan,self.prod,create=True)
        self.selected.write_bytes(self.candidate)
        self.plan['installed_compose_sha256'] = p.sha(self.selected)
        self.commands = []
        self.candidate_state = {'Id':'candidate','State':{'Running':True}}
        self.restored_state = {'Id':'restored-e12','State':{'Running':True}}
        self.inspect = Mock(side_effect=[self.candidate_state,self.restored_state])

    @staticmethod
    def item(path):
        return {'path':str(path),'sha256':p.sha(path)}

    def restore(self, empty=lambda: None):
        def owned(state, role, expected=None):
            return (state == self.candidate_state and expected == 'candidate' if role == 'candidate'
                    else state == self.restored_state)
        def run(argv, log, timeout):
            self.commands.append(argv)
            if argv[0] == self.prod/'stratactl':
                self.assertEqual(argv,[self.prod/'stratactl','rollback',self.backup])
                self.selected.write_bytes(argv[-1].read_bytes())
        return p.recover_selection(self.plan,self.prod,['docker','compose'],'old','candidate',
                                   inspect=self.inspect,owned=owned,empty=empty,run=run)

    def test_candidate_pin_drift_does_not_prevent_exact_rollback(self):
        self.proof.write_bytes(b'changed after selection')
        self.assertEqual(self.restore(),self.restored_state)
        self.assertEqual(self.selected.read_bytes(),self.original)
        self.assertEqual(len(self.commands),2)

    def test_rollback_rejects_untrusted_backup_before_stopping(self):
        bad = self.prod.parent/'outside.yaml'; bad.write_bytes(self.original)
        self.plan['destinations']['backup'] = str(bad)
        with self.assertRaisesRegex(RuntimeError,'Unsafe rollback backup path'):
            self.restore()
        self.assertEqual(self.commands,[])

    def test_rollback_never_overwrites_or_follows_symlink(self):
        self.selected.write_bytes(self.original)
        with self.assertRaises(FileExistsError):
            p.rollback_backup(self.plan,self.prod,create=True)
        target = self.prod/'linked.yaml'; target.write_bytes(self.original)
        self.backup.unlink(); self.backup.symlink_to(target)
        with self.assertRaisesRegex(RuntimeError,'Unsafe rollback backup path'):
            p.rollback_backup(self.plan,self.prod,create=True)
        self.assertEqual(target.read_bytes(),self.original)

    def test_tampered_backup_or_parent_runtime_refuses_restore(self):
        self.backup.chmod(0o600); self.backup.write_bytes(b'changed Compose')
        with self.assertRaisesRegex(RuntimeError,'Rollback backup differs'):
            self.restore()
        self.assertEqual(self.commands,[])
        self.backup.write_bytes(self.original)
        Path(self.plan['before']['binary']['path']).write_bytes(b'wrong e12 ELF')
        self.inspect.reset_mock(side_effect=True); self.inspect.side_effect=[self.candidate_state]
        with self.assertRaisesRegex(RuntimeError,'Artifact changed'):
            self.restore()
        self.assertEqual(self.commands,[])

    def test_backup_rechecked_after_candidate_stops(self):
        def mutate_backup():
            self.backup.chmod(0o600); self.backup.write_bytes(b'changed during stop')
        with self.assertRaisesRegex(RuntimeError,'Rollback backup differs'):
            self.restore(empty=mutate_backup)
        self.assertEqual(len(self.commands),1)


class InstalledHelperTest(unittest.TestCase):
    def test_render_scrubs_environment_without_changing_probe_code(self):
        result = SimpleNamespace(returncode=0,stdout=b'{"status":"PASS"}')
        C = SimpleNamespace(run=Mock(return_value=result),data=lambda _: {'status':'PASS'})
        code = '# Exact pinned probe bytes\n'
        payload = b'{"action":"render"}\n'
        self.assertEqual(p.installed_helper(C,'candidate','/src/candidate.json','render',code,payload),{'status':'PASS'})
        C.run.assert_called_once_with(['docker','exec','-i','candidate','/usr/bin/env','-i',
            'PATH=/usr/local/bin:/usr/bin:/bin','HOME=/tmp','LANG=C.UTF-8','PYTHONDONTWRITEBYTECODE=1',
            'python3','-B','-c',code,'/src/candidate.json'],input=payload,timeout=210)
        C.run.reset_mock()
        payload = b'{"action":"probe"}\n'
        p.installed_helper(C,'restored-e12','/src/e12.json','probe',code,payload)
        C.run.assert_called_once_with(['docker','exec','-i','restored-e12','/usr/bin/env',
            'PYTHONDONTWRITEBYTECODE=1','python3','-B','-c',code,'/src/e12.json'],input=payload,timeout=210)

if __name__=='__main__':unittest.main()
