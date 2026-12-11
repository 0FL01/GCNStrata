"""CPU config, bank, dispatch and frozen same-ELF recipe boundaries."""
import copy
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from test_composition_numerical_policy import expert_log
from test_dense_numerical_policy import dense_log
import test_numerical_policy as baseline
import qsa_output_recipe as R

N, gate = baseline.P, baseline.gate


def qsa_log():
    rows = [f'DENSE_W4_PROFILE math={N.QSA_OUTPUT_PROFILE} layout={N.DENSE_LAYOUT} layers=10 banks=10 '
            'payload_bytes=57671680 originals_retained=1 prefill=fp16-expansion-each-call decode=w4a8-direct-f32']
    for layer in range(3, 40, 4):
        rows.append(f'DENSE_W4_BANK dev={layer//10} layer={layer} name=blk.{layer}.attn_output.weight '
                    'K=4096 M=2048 source_bytes=8912896 packed_bytes=5767168 verified_bytes=5767168 '
                    'full_payload_fnv=0000000000000001')
    for dev in range(4):
        count = (2, 3, 2, 3)[dev]
        rows.append(f'DENSE_W4_OWNER_COMPLETE math={N.QSA_OUTPUT_PROFILE} layout={N.DENSE_LAYOUT} dev={dev} '
                    f'first={dev*10} last={dev*10+10} banks={count} payload_bytes={count*5767168} '
                    f'verified_bytes={count*5767168} full_byte_readback=1 fp16_finite=1 originals_retained=1')
    return '\n'.join(rows) + '\n'


def phase():
    base, _, policy, _ = baseline.NumericalPolicyTest().fixtures()
    base['env'].update({N.W4A4_CONTROL:'g16-g32pp','STRATA_Q4_HC_HPA_WEIGHTS':'1'})
    candidate = copy.deepcopy(base)
    candidate['env'].update(N.QSA_OUTPUT_DELTA)
    return base, candidate, policy


class QsaOutputPolicy(unittest.TestCase):
    def test_single_delta_on_phase_and_original_hc_router(self):
        base, cand, policy = phase()
        plan = {'schema':N.NATIVE_SCHEMA, 'policy':policy, 'numerical_transition':R.TRANSITION}
        p = {'binary':'/test/strata','source_commit':'c'*40,'elf_sha256':'d'*64,'drafter':'dflash2','spec':8}
        arms = {'reference':p, 'candidate':dict(p)}
        self.assertEqual(N.native_transition(plan,arms,{'reference':base,'candidate':cand}),N.QSA_OUTPUT_DELTA)
        self.assertEqual(N.resolved_implementation(base['env']),'w4a4-phase')
        self.assertEqual(N.resolved_implementation(cand['env']), N.QSA_OUTPUT_IMPL)
        for f, v in (('binary','/test/other'),('source_commit','e'*40),('elf_sha256','f'*64)):
            with self.subTest(field=f), self.assertRaises(RuntimeError):
                N.native_transition(plan,{'reference':p,'candidate':dict(p,**{f:v})},{'reference':base,'candidate':cand})
        for key, value in ((N.W4A4_CONTROL,'g16-g32pp-image-original'), (N.W4A4_CONTROL,'g16-g32pp-coeff16'),
                           (N.DENSE_CONTROL,'1'),
                           (N.CONTROL,'dot8'), (N.ROUTER_CONTROL,'1'), (N.COMPOSITION_CONTROL,'1'), ('STRATA_Q4_HC_DOT2','2')):
            changed = copy.deepcopy(cand); changed['env'][key] = value
            with self.subTest(key=key), self.assertRaises(RuntimeError):
                N.qsa_output_config_transition(base,changed,policy,R.TRANSITION)
        with self.assertRaises(RuntimeError):
            N.config_transition(base,cand,policy,R.TRANSITION)  # no inherited HTTP numerical admission

    def test_bank_extent_and_exact_owner_distribution(self):
        log = expert_log() + qsa_log()
        banks = N.bank_witness(log, N.QSA_OUTPUT_IMPL)
        self.assertEqual(banks['experts'], N.bank_witness(expert_log(),'w4a4-phase'))
        self.assertEqual(banks['dense']['extra_bytes'], 57671680)
        self.assertEqual([x['banks'] for x in banks['dense']['owners'].values()], [2,3,2,3])
        self.assertTrue(N.bank_log_ready(log,N.QSA_OUTPUT_IMPL))
        self.assertFalse(N.bank_log_ready(qsa_log(),N.QSA_OUTPUT_IMPL))
        self.assertFalse(N.bank_log_ready(expert_log(),N.QSA_OUTPUT_IMPL))
        cases = (log.replace('blk.3.attn_output.weight','blk.3.attn_q.weight',1),
                 log.replace('dev=0 layer=3','dev=1 layer=3',1),
                 log.replace('verified_bytes=5767168','verified_bytes=5767167',1),
                 log.replace('fp16_finite=1','fp16_finite=0',1),
                 log.replace('prefill=fp16-expansion-each-call','prefill=hidden-q8',1),
                 log.replace(N.QSA_OUTPUT_PROFILE,N.DENSE_PROFILE),
                 expert_log()+dense_log(), log + 'QWEN4_ROUTER_PROFILE changed=1\n',
                 '\n'.join(log.splitlines()[:-1]))
        for bad in cases:
            with self.assertRaises(RuntimeError):
                N.bank_witness(bad, N.QSA_OUTPUT_IMPL)

    def test_both_consumer_paths_require_every_selected_layer(self):
        rows = [f'DENSE_W4_QSA_OUTPUT path={path} layer={layer}' for path in ('prefill','verifier-record')
                for layer in range(3,40,4)]
        self.assertTrue(N.runtime_witness('\n'.join(rows),N.QSA_OUTPUT_IMPL)['graph_records_are_not_execution_counts'])
        for broken in (rows[:-1], rows+[rows[0]], rows+['DENSE_W4_QSA_OUTPUT path=prefill layer=0']):
            with self.assertRaises(RuntimeError):
                N.runtime_witness('\n'.join(broken),N.QSA_OUTPUT_IMPL)

    def test_executable_recipe_and_real_cpu_driver_preflight(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            pack = root/'pack'; pack.mkdir()
            def fixture(path, data):
                path.write_bytes(data if isinstance(data,bytes) else json.dumps(data).encode())
                return {'path':str(path),'sha256':R.sha(path)}
            # CPU test-only stand-ins. They are never submitted to Docker and
            # this metadata is deliberately not retained as build evidence.
            elf = fixture(root/'strata',b'\x7fELF synthetic test')
            target = fixture(root/'target.gguf',b'synthetic target')
            weights = fixture(pack/'experts.bin',b'synthetic weights')
            model_pins = fixture(root/'model-pins.json',{r['path']:r['sha256'] for r in (target,weights)})
            draft = {fmt:fixture(root/f'draft-{fmt}.gguf',fmt.encode()) for fmt in ('Q4_0','Q8_0','BF16')}
            config, _, policy = phase()
            config['args'][1]=target['path']
            config['args'].extend(('--pack',str(pack)))
            config['env'].update(STRATA_DFLASH2_TARGET=target['path'], STRATA_DFLASH2=draft['Q4_0']['path'])
            policy['drafter']=draft['Q4_0']
            policy['companions']={k:draft[k] for k in ('Q8_0','BF16')}
            cfg = fixture(root/'phase.json',config)
            image = gate.q.IMAGE
            build = fixture(root/'build.json',{'schema':R.BUILD_SCHEMA,'source_commit':'a'*40,
                            'binary':elf, 'architecture':'gfx906','runtime_image':image})
            corpus = fixture(root/'corpus.json',{'config_sha256':cfg['sha256'],
                'sampling':dict(temperature=0,top_k=1,top_p=1,seed=1234,min_p=0,repetition_penalty=1,
                                frequency_penalty=0,presence_penalty=0),
                'rows':[{'ids':[2,3], 'cap':64,'request_sha256':'f'*64,'task_id':str(i)} for i in range(2)]})
            corpus['render_config_sha256']=cfg['sha256']
            rows = {str(n):{'ids':[1]*n, 'input_sha256':gate.q.ids_sha([1]*n)} for n in (256,2048,65536,349000)}
            context = fixture(root/'context.json',rows)
            template = fixture(root/'template.json',{'schema':N.NATIVE_SCHEMA,'image':image,'policy':policy,
                'mounts':[str(root)],'locks':[],'corpus':corpus,'fixtures':context,'base_index':0,'other_index':1,
                'candidate':{'config_sha256':cfg['sha256']}, 'numerical_transition':{'kind':N.W4A4_PHASE_PROFILE,
                                                'environment_delta':{N.W4A4_CONTROL:'g16-g32pp'}}})
            out = root/'packet'
            args = [sys.executable,'-B',R.__file__,'--out',str(out)]
            for name, value in (('template',template),('phase-config',cfg),('build',build),('model-pins',model_pins)):
                args += ['--'+name,value['path'],'--'+name+'-sha256',value['sha256']]
            subprocess.run(args,capture_output=True,check=True)
            plan = out/'plan.json'
            run = [sys.executable,'-B',gate.__file__,'--check-only','--plan',str(plan),'--plan-sha256',R.sha(plan),
                   '--out',str(root/'no-hardware-output'),'--mode','state']
            admitted = subprocess.run(run+['--gdn-full'],text=True,capture_output=True,check=True)
            self.assertEqual(json.loads(admitted.stdout)['policy'], N.QSA_OUTPUT_PROFILE)
            self.assertFalse((root/'no-hardware-output').exists())
            failed = subprocess.run(run,text=True,capture_output=True)
            self.assertNotEqual(failed.returncode,0)
            self.assertIn('requires --gdn-full',failed.stderr)
            (pack/'experts.bin').write_bytes(b'tampered')
            badpin = subprocess.run(run+['--gdn-full'],text=True,capture_output=True)
            self.assertNotEqual(badpin.returncode,0)
            self.assertIn('pin changed',badpin.stderr)


if __name__ == '__main__':
    unittest.main()
