#!/usr/bin/env python3
"""CPU-only composite reference tests with synthetic files; no API or model calls."""
import copy
from pathlib import Path
import tempfile
import unittest
import agentops_http_candidate as C
import agentops_http_window as W
import test_agentops_http_candidate as T


class CompositeReference(unittest.TestCase):
    def fixture(self,root):
        plan=T.FrozenInputs().make_reference(root)
        identity=C.load(root/'live-r0/run.json')['identity']
        old={'source_commit':'1'*40,'elf_sha256':'2'*64,'config_sha256':'3'*64}
        package=C.load(root/'live-r0/private/replay.json')
        package['rows'][0]['expected_usage']={'prompt_tokens':9}
        external=root/'executed-replay.json';external.write_bytes(C.encoded(package))
        current=copy.deepcopy(package);current['rows'][0]['request']={'different_live_tool_call_id':'untouched'}
        current['rows'][0]['request_sha256']=C.digest(C.encoded(current['rows'][0]['request']))
        (root/'live-r0/private/replay.json').write_bytes(C.encoded(current))
        renderer={'source':'synthetic-pinned-renderer'}
        def binding(value):
            return {'elf_sha256':value['elf_sha256'],'config_sha256':value['config_sha256'],
                'loaded':True,'idle':True,'auth':True,'argv_sha256':'4'*64,'environment_sha256':'5'*64,
                'renderer':renderer,'pid':12,'start_ticks':123,'runtime_policy':{}}
        def witness(value):
            return {'kind':'agentops-rendered-input-witness','config_sha256':value['config_sha256'],
                'package_sha256':C.digest(C.encoded(package)),'renderer':renderer,
                'rows':[{'request_sha256':package['rows'][0]['request_sha256'],
                         'token_count':9,'token_ids_sha256':'6'*64}]}
        before={'status':'PASS','binding':binding(old),'witness':witness(old)}
        after={'status':'PASS','binding':binding(identity),'witness':witness(identity)}
        def runtime(value):return {'binary':{'sha256':value['elf_sha256']},'config':{'sha256':value['config_sha256']}}
        receipt={'schema':1,'kind':'agentops-owned-candidate-window','status':'COMPLETE','qualification':'PASS',
            'lease_exit':0,'production_selected':False,'owned_forward_closed':True,
            'candidate_closed':{'status':'COMPLETE','owned_cleanup':True,'production_selected':False},
            'sandboxes_before':{'containers':[],'volumes':[]},'sandboxes_after':{'containers':[],'volumes':[]},
            'comparison':{'all_tasks_successful_both_arms':True,'exact_frozen_replay':True},
            'candidate_identity':identity,'reference_identity':old,'wrapper_source_commit':'7'*40,
            'production_before':{'status':'PASS','binding':binding(old)},
            'production_after':{'status':'PASS','binding':binding(old)},
            'candidate_before':{'source_commit':identity['source_commit'],'binding':binding(identity)},
            'reference_files':{**plan['reference']['files'],'live-r0/private/replay.json':C.sha(external)},
            'implementation_sha256':plan['harness']['implementation_sha256'],
            'runs':[{'name':n,'exit_code':0,'status':'PASS'} for n in ('live-r0','live-r1','replay-r0')],
            'input_identity':W.witness_match(before,after,package,runtime(old),runtime(identity))}
        supervisor=root/'supervisor.py';supervisor.write_text('# synthetic frozen supervisor; never executed\n')
        receipt['supervisor_sha256']=C.sha(supervisor)
        build={'status':'RUNTIME_BUILD_PASS','source_commit':'8'*40,'source_tree':'9'*40,
            'source_archive_sha256':'a'*64,'gpu_execution':False,'production_changed':False,
            'elfs':{'test-native':{'bytes':1234,'sha256':identity['elf_sha256']}}}
        build_path=root/'build.json';build_path.write_bytes(C.encoded(build))
        bridge={'status':'PUBLIC_SOURCE_EXACT_ELF_BRIDGE_PASS','original_qualification_source_commit':identity['source_commit'],
            'original_elf_sha256':identity['elf_sha256'],'rebuilt_elf_sha256':identity['elf_sha256'],
            'public_source_commit':build['source_commit'],'public_source_tree':build['source_tree'],
            'public_source_archive_sha256':build['source_archive_sha256'],'elf_bytes':1234,
            'public_build_receipt_sha256':C.sha(build_path),'hardware_requalification_claim':False,
            'qualification_receipts_rewritten':False}
        bridge_path=root/'bridge.json';bridge_path.write_bytes(C.encoded(bridge))
        replay=C.load(root/'replay-r0/run.json')
        replay.update(package_sha256=C.digest(C.encoded(package)),input_witness_sha256=C.digest(C.encoded(after['witness'])))
        for name,value in [('receipt.private.json',receipt),('replay-r0/run.json',replay),
            ('baseline-input-witness.private.json',before),('candidate-input-witness.private.json',after['witness']),
            ('candidate-witness-binding.private.json',after['binding'])]:
            (root/name).write_bytes(C.encoded(value))
        plan['reference']={'kind':'candidate-window-v1','directory':str(root),
            'files':{name:C.sha(root/name) for name in W.CANDIDATE_REFERENCE_FILES},
            'replay_package':{'path':str(external),'sha256':C.sha(external)},
            'supervisor':{'path':str(supervisor),'sha256':C.sha(supervisor),'source_commit':'7'*40},
            'source_bridge':{'path':str(bridge_path),'sha256':C.sha(bridge_path)},
            'public_build':{'path':str(build_path),'sha256':C.sha(build_path)}}
        return plan

    def test_live_and_executed_replay_keep_independent_original_bytes(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);plan=self.fixture(root);before={str(p):p.read_bytes() for p in root.rglob('*') if p.is_file()}
            result=W.reference(plan)
            self.assertEqual(result['package_path'],str(root/'executed-replay.json'))
            self.assertNotEqual(result['package'],C.load(root/'live-r0/private/replay.json'))
            self.assertEqual(result['identity']['source_commit'],'a'*40)
            self.assertEqual(result['selected_identity']['source_commit'],'8'*40)
            self.assertEqual(result['identity']['elf_sha256'],result['selected_identity']['elf_sha256'])
            self.assertEqual(before,{str(p):p.read_bytes() for p in root.rglob('*') if p.is_file()})

    def test_measured_canonical_build_needs_no_relabelled_source_bridge(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);plan=self.fixture(root);ref=plan['reference']
            build=C.load(root/'build.json')
            build.update(status='FINAL_COMBINED_NATIVE_BUILD_PASS',source_commit='a'*40)
            (root/'build.json').write_bytes(C.encoded(build))
            ref.pop('source_bridge');ref.pop('public_build')
            ref['canonical_build']={'path':str(root/'build.json'),'sha256':C.sha(root/'build.json')}
            result=W.reference(plan)
            self.assertEqual(result['identity'],result['selected_identity'])
            build['source_commit']='b'*40
            (root/'build.json').write_bytes(C.encoded(build));ref['canonical_build']['sha256']=C.sha(root/'build.json')
            with self.assertRaisesRegex(RuntimeError,'canonical measured'):W.reference(plan)

    def test_decode_build_is_bound_only_under_explicit_kernel_reference_kind(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);plan=self.fixture(root);ref=plan['reference']
            ref.pop('source_bridge');ref.pop('public_build')
            ref['kind']=W.kernel_policy.REFERENCE_KIND
            build={'status':'COMPILE_LINK_PASS','source_commit':'a'*40,'sha256':{'strata':'b'*64},
                   'gpu_execution':False,'source_manifest_sha256':'c'*64,'ggml_tracked_status':'',
                   'flags':{'STRATA_GEOMETRY':'q4_lite','CMAKE_HIP_ARCHITECTURES':'gfx906'}}
            identity=C.load(root/'receipt.private.json')['candidate_identity']
            build['sha256']['strata']=identity['elf_sha256']
            path=root/'decode-build.json';path.write_bytes(C.encoded(build))
            ref['decode_build']={'path':str(path),'sha256':C.sha(path)}
            _,measured,selected,_=W.candidate_reference(ref,root)
            self.assertEqual(measured,selected)
            ref['kind']='candidate-window-v1'
            with self.assertRaises(RuntimeError):W.candidate_reference(ref,root)
            ref['kind']=W.kernel_policy.REFERENCE_KIND
            for key,value in [('source_commit','0'*40),('gpu_execution',True),('ggml_tracked_status',' M file')]:
                bad=copy.deepcopy(build);bad[key]=value;path.write_bytes(C.encoded(bad));ref['decode_build']['sha256']=C.sha(path)
                with self.assertRaises(RuntimeError):W.candidate_reference(ref,root)

    def test_other_live_generated_package_cannot_replace_executed_bytes(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);plan=self.fixture(root);p=root/'live-r0/private/replay.json'
            plan['reference']['replay_package']={'path':str(p),'sha256':C.sha(p)}
            with self.assertRaisesRegex(RuntimeError,'executed reference replay'):W.reference(plan)

    def test_incomplete_cleanup_or_modified_actual_outcomes_refused(self):
        mutations=[('receipt.private.json',lambda r:r.update(lease_exit=255)),
            ('receipt.private.json',lambda r:r.update(lease_exit=False)),
            ('receipt.private.json',lambda r:r['candidate_closed'].update(owned_cleanup=False)),
            ('receipt.private.json',lambda r:r['production_after']['binding'].update(argv_sha256='0'*64)),
            ('receipt.private.json',lambda r:r.update(qualification='FAIL')),
            ('receipt.private.json',lambda r:r.update(errors=[{'type':'TimeoutError'}])),
            ('live-r0/run.json',lambda r:r['results'][0].update(status='failure')),
            ('live-r0/run.json',lambda r:r['results'].pop()),
            ('live-r1/run.json',lambda r:r['results'][0]['totals'].update(counts_complete=False)),
            ('replay-r0/run.json',lambda r:r['rows'][0].update(counters_exact=False)),
            ('candidate-input-witness.private.json',lambda r:r['rows'][0].update(token_ids_sha256='0'*64))]
        for name,mutate in mutations:
            with self.subTest(name=name),tempfile.TemporaryDirectory() as d:
                root=Path(d);plan=self.fixture(root);p=root/name;r=C.load(p);mutate(r);p.write_bytes(C.encoded(r))
                plan['reference']['files'][name]=C.sha(p)
                with self.assertRaises(RuntimeError):W.reference(plan)

    def test_only_exact_elf_source_bridge_and_bound_build_are_admitted(self):
        mutations=[lambda r:r.update(original_qualification_source_commit='0'*40),
                   lambda r:r.update(rebuilt_elf_sha256='0'*64),
                   lambda r:r.update(public_source_commit='0'*40),
                   lambda r:r.update(elf_bytes=1235),
                   lambda r:r.update(hardware_requalification_claim=True),
                   lambda r:r.update(qualification_receipts_rewritten=True)]
        for mutate in mutations:
            with tempfile.TemporaryDirectory() as d:
                root=Path(d);plan=self.fixture(root);p=root/'bridge.json';r=C.load(p);mutate(r);p.write_bytes(C.encoded(r))
                plan['reference']['source_bridge']['sha256']=C.sha(p)
                with self.assertRaisesRegex(RuntimeError,'exact public source/ELF bridge'):W.reference(plan)

    def test_unsupported_kind_missing_closure_or_unpinned_file_refused(self):
        for kind in ('unknown-kind','missing-file','changed-supervisor'):
            with self.subTest(kind=kind),tempfile.TemporaryDirectory() as d:
                root=Path(d);plan=self.fixture(root)
                if kind=='unknown-kind':plan['reference']['kind']='any-completed-run'
                elif kind=='missing-file':plan['reference']['files'].pop('candidate-witness-binding.private.json')
                else:(root/'supervisor.py').write_text('# modified\n')
                with self.assertRaises(RuntimeError):W.reference(plan)


    def test_completed_new_receipt_can_be_the_next_reference_without_rewriting_package(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);plan=self.fixture(root);first=W.reference(plan)
            receipt=C.load(root/'receipt.private.json')
            receipt['reference_files']=copy.deepcopy(plan['reference']['files'])
            receipt['reference_scope']=first['scope']
            receipt['executed_replay_package']=W.executed_package(first['replay'],first['package'])
            self.assertNotIn('live-r0/private/replay.json',receipt['reference_files'])
            (root/'receipt.private.json').write_bytes(C.encoded(receipt))
            plan['reference']['files']['receipt.private.json']=C.sha(root/'receipt.private.json')
            second=W.reference(plan)
            self.assertEqual(first['package'],second['package'])
            self.assertEqual(first['package_path'],second['package_path'])
            self.assertEqual(first['identity'],second['identity'])
            self.assertEqual(first['selected_identity'],second['selected_identity'])
            for mutation in ('missing','count','hash'):
                bad=copy.deepcopy(receipt)
                if mutation=='missing':bad.pop('executed_replay_package')
                elif mutation=='count':bad['executed_replay_package']['request_count']+=1
                else:bad['executed_replay_package']['sha256']='0'*64
                (root/'receipt.private.json').write_bytes(C.encoded(bad))
                plan['reference']['files']['receipt.private.json']=C.sha(root/'receipt.private.json')
                with self.subTest(mutation=mutation),self.assertRaises(RuntimeError):W.reference(plan)

    def test_completed_replay_binding_rejects_partial_or_other_bytes(self):
        package={'rows':[{}]};replay={'package_sha256':C.digest(C.encoded(package)),'rows':[{}]}
        self.assertEqual(W.executed_package(replay,package),{'sha256':replay['package_sha256'],'request_count':1})
        for bad in ({**replay,'rows':[]},{**replay,'package_sha256':'0'*64}):
            with self.assertRaises(RuntimeError):W.executed_package(bad,package)


if __name__=='__main__':unittest.main(verbosity=2)
