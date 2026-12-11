import copy
from pathlib import Path
import sys
import unittest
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


if __name__=='__main__':unittest.main()
