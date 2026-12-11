"""The unchanged-active annex binds task hashes, not just task names."""
import copy
import unittest

import agentops_http_window as W
import agentops_mtp_original_release as M


class Metadata(unittest.TestCase):
    def test_actual_task_digest_map_and_negative_controls(self):
        tasks = {name: str(i) * 64 for i, name in enumerate(W.TASKS)}
        run = {'tasks': copy.deepcopy(tasks), 'status': 'PASS', 'identity': M.IDENTITY,
               'sampling': copy.deepcopy(W.SAMPLING), 'limits': copy.deepcopy(W.LIMITS),
               'implementation_sha256': 'a' * 64, 'results': [{'status': 'success'} for _ in W.TASKS]}
        M.live_metadata(run, 'a' * 64, tasks)
        bad = copy.deepcopy(run); bad['tasks'][W.TASKS[0]] = 'f' * 64
        with self.assertRaises(RuntimeError): M.live_metadata(bad, 'a' * 64, tasks)
        bad = copy.deepcopy(run); bad['tasks'] = list(tasks)
        with self.assertRaises(RuntimeError): M.live_metadata(bad, 'a' * 64, tasks)
        bad = copy.deepcopy(run); bad['sampling']['seed'] = 999
        with self.assertRaises(RuntimeError): M.live_metadata(bad, 'a' * 64, tasks)
        bad = copy.deepcopy(run); bad['results'][-1]['status'] = 'failure'
        with self.assertRaises(RuntimeError): M.live_metadata(bad, 'a' * 64, tasks)


if __name__ == '__main__': unittest.main()
