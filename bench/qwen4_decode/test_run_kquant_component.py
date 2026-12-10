import copy
import os
from pathlib import Path
import subprocess
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).parent))
import run_kquant_component as gate


def records(width=1):
    return ([{'kind':'parity','different_words':0,'nonfinite':0},
             {'kind':'case_pass','layer':10,'T':width},
             {'status':'PASS_KQUANT_COMPONENT','cases':1,'skipped_unsupported':0,'variants':6,'checked_bytes':100}]
            + [{'kind':'timing','layer':10,'T':width,'rows':r,'lds':lds,'phase':phase,'abba_ms':[1.,.8,.8,1.]}
               for r in (1,2,4) for lds in (False,True) for phase in (0,1,2)])


class Admission(unittest.TestCase):
    def test_complete_native_coverage(self):
        closure, timings = gate.validate_closure(records(), {(10,1)})
        self.assertEqual(closure['cases'], 1)
        self.assertEqual(len(timings),18)

    def test_partial_duplicate_cases_rejected(self):
        for fixture in (records()[1:], records()+[{'kind':'case_pass','layer':10,'T':1}],
                        records()+[records()[2]], records()[:-1]):
            with self.assertRaises(RuntimeError):
                gate.validate_closure(fixture, {(10,1)})

    def test_inactive_or_nonfinite_oracle_rejected(self):
        for key in ('different_words','nonfinite'):
            fixture=records();fixture[0][key]=1
            with self.assertRaises(RuntimeError):gate.validate_closure(fixture,{(10,1)})

    def test_bad_timing_rejected(self):
        for value in (0, -1, float('nan'), float('inf')):
            fixture=records();fixture[-1]['abba_ms'][0]=value
            with self.assertRaises(RuntimeError):gate.validate_closure(fixture,{(10,1)})

    def test_ambient_loader_and_gpu_knobs_not_inherited(self):
        with patch.dict(os.environ, {'LD_PRELOAD':'bad.so','HIP_VISIBLE_DEVICES':'3','STRATA_EXPERT_V2':'1'}):
            result=gate.controlled_env({'env':{'STRATA_Q4_HC':'1'}},2)
        self.assertNotIn('LD_PRELOAD',result)
        self.assertNotIn('STRATA_EXPERT_V2',result)
        self.assertEqual(result['ROCR_VISIBLE_DEVICES'],'2')
        self.assertEqual(result['HIP_VISIBLE_DEVICES'],'0')

    def test_changed_reference_and_provider_controls_rejected(self):
        for values in ({'STRATA_EXPERT_V2':'0'},{'LD_LIBRARY_PATH':'/else'},
                       {'STRATA_VERIFY_PROFILE':'1'},{'HSA_OVERRIDE_GFX_VERSION':'9.0.0'}):
            with self.assertRaises(RuntimeError):gate.controlled_env({'env':values},0)

    def test_known_drafter_profile_is_not_a_timing_observer(self):
        result=gate.controlled_env({'env':{'STRATA_DFLASH2_QWEN_PROFILE':'mixed'}},3)
        self.assertEqual(result['STRATA_DFLASH2_QWEN_PROFILE'],'mixed')

    def test_bounds_and_duplicate_fixture_rejected(self):
        for values in ('1,1','0','9',''):
            with self.assertRaises((RuntimeError,ValueError)):gate.numbers(values,range(1,9))
        for device in (-1,4):
            with self.assertRaises(RuntimeError):gate.controlled_env({'env':{}},device)

    def test_actual_intermediate_widths_require_their_own_coverage(self):
        self.assertEqual(gate.numbers('7,3,6,5',range(1,9)),[3,5,6,7])
        for width in (3,5,6,7):
            closure,timings=gate.validate_closure(records(width),{(10,width)})
            self.assertEqual(closure['cases'],1)
            self.assertEqual(len(timings),18)
            with self.assertRaises(RuntimeError):
                gate.validate_closure(records(4),{(10,width)})

    def test_owned_process_group_is_terminated_and_reaped(self):
        child=subprocess.Popen([sys.executable,'-c','import time;time.sleep(30)'],start_new_session=True)
        try:
            gate.stop_owned(child)
            self.assertIsNotNone(child.returncode)
        finally:
            if child.poll() is None:child.kill();child.wait(timeout=5)

    def test_completed_child_is_not_signalled(self):
        child=subprocess.Popen([sys.executable,'-c','pass'],start_new_session=True);child.wait(timeout=5)
        with patch.object(os,'killpg',side_effect=AssertionError('completed process signalled')):
            gate.stop_owned(child)

    def test_unresolved_provider_refused(self):
        result=subprocess.CompletedProcess([],0,stdout='libamdhip64.so.7 => not found\n',stderr='')
        with patch.object(subprocess,'run',return_value=result):
            with self.assertRaises(RuntimeError):gate.loader_paths(Path('/probe'),{})

    def test_unknown_loader_line_refused(self):
        result=subprocess.CompletedProcess([],0,stdout='unrecognized loader output\n',stderr='')
        with patch.object(subprocess,'run',return_value=result):
            with self.assertRaises(RuntimeError):gate.loader_paths(Path('/probe'),{})


if __name__=='__main__':unittest.main()
