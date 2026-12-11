"""CPU ownership tests; never create a container or acquire a GPU lease."""
import copy
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import agentops_inherited_http as I


class InheritedOwnership(unittest.TestCase):
    def test_only_live_exclusive_four_gpu_descendant_is_admitted(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory); binding = base / 'binding.private.json'; binding.write_text('{}\n')
            plan = {'job': '044-native-quality', 'campaign': {'plan': {'path': str(base / 'lease-plan.private.json'),
                    'sha256': 'a' * 64}, 'binding_sha256': I.C.sha(binding)}}
            row = {'job': plan['job'], 'pid': 123, 'start_ticks': 456,
                   'resources': {'exclusive': True, 'gpus': [0, 1, 2, 3]}}
            class Resources:
                registry = {'jobs': [copy.deepcopy(row)]}
                descendant = True
                def validate_lease(self, *args): return {'owner': 'synthetic-owner'}
                def read_registry(self, *args): return self.registry
                def is_descendant(self, *args): return self.descendant
            resources = Resources()
            with patch.dict(os.environ, {'QWEN4_CAMPAIGN_JOB': plan['job'], 'ROCR_VISIBLE_DEVICES': '0,1,2,3'}):
                self.assertEqual(I.check_reservation(resources, base, plan), {'owner': 'synthetic-owner'})
                for mutation in ('wrong-job', 'nonexclusive', 'subset', 'overlap', 'not-descendant'):
                    resources.registry = {'jobs': [copy.deepcopy(row)]}; resources.descendant = True
                    job = resources.registry['jobs'][0]
                    if mutation == 'wrong-job': job['job'] = 'another-job'
                    if mutation == 'nonexclusive': job['resources']['exclusive'] = False
                    if mutation == 'subset': job['resources']['gpus'] = [0]
                    if mutation == 'overlap': resources.registry['jobs'].append(copy.deepcopy(row))
                    if mutation == 'not-descendant': resources.descendant = False
                    with self.subTest(mutation=mutation), self.assertRaises(RuntimeError):
                        I.check_reservation(resources, base, plan)

    def test_finish_control_is_exactly_packet_and_plan_bound(self):
        value = {'kind': 'agentops-inherited-finish-v1', 'plan_sha256': 'a' * 64, 'packet_id': 'b' * 32}
        self.assertTrue(I.finish_matches(value, 'a' * 64, 'b' * 32))
        for key in value:
            changed = dict(value); changed[key] = 'foreign'
            self.assertFalse(I.finish_matches(changed, 'a' * 64, 'b' * 32))
        self.assertFalse(I.finish_matches(dict(value, extra=True), 'a' * 64, 'b' * 32))


if __name__ == '__main__': unittest.main()
