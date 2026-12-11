from contextlib import contextmanager, redirect_stdout
import io
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from modality_resident_dual_witness import DUAL_BYTES, ORIGINAL, PHASE, POLICY
from run_dual_admission import main, shortfall
import run_dual_admission as A
from test_modality_resident_dual_witness import sample


class TestShortfall(unittest.TestCase):
    profile = (f'QWEN4_MODALITY_PROFILE policy={POLICY} text_leaf={PHASE} image_leaf={ORIGINAL} '
               'signal=validated_GENI sticky=compatible_prefix transition=full_cache_flush '
               'storage=resident_dual owners=4 disk_sessions=refused\n')
    refusal = (f'strata generate: resident dual CUDA1 cannot retain all 2560 slots: '
               f'cache_bytes={DUAL_BYTES[1]} available_after_reserves=10780367912 admitted=2529\n')

    def test_exact_secondary_shortfall(self):
        self.assertEqual(shortfall(self.profile + self.refusal, 1, True),
                         dict(dev=1, cache_bytes=DUAL_BYTES[1], available_after_reserves=10780367912, admitted=2529))

    def test_not_a_shortfall(self):
        for log, code, eof in (
            (self.refusal, 1, True),
            (self.profile + self.refusal, 1, False),
            (self.profile + self.refusal, 137, True),
            (self.profile + self.refusal + 'READY 350000 stop\n', 1, True),
            (self.profile + self.refusal.replace('10780367912', '0'), 1, True),
            (self.profile + self.refusal.replace('2529', '2560'), 1, True),
            (self.profile + self.refusal.replace(str(DUAL_BYTES[1]), str(DUAL_BYTES[2]+1)), 1, True),
            (self.profile + self.refusal + self.refusal, 1, True),
            (self.profile + 'strata generate: layer split: CUDA1 free memory: device lost\n'+self.refusal, 1, True),
            (self.profile + 'strata generate: layer split, CUDA1 expert cache: allocation failed\n', 1, True),
        ):
            with self.subTest(log=log, code=code, eof=eof):
                self.assertIsNone(shortfall(log, code, eof))

    def test_primary_needs_room_and_correct_profile(self):
        free = DUAL_BYTES[0] + (950 << 20) - 1024
        line = ('strata generate: resident dual CUDA0 cannot retain all 2560 slots: '
                f'cache_bytes={DUAL_BYTES[0]} free_bytes={free} existing_reserve_mib=950 pairs=2560 requested=-1\n')
        self.assertEqual(shortfall(self.profile+line, 1, True)['available_after_reserves'], DUAL_BYTES[0]-1024)
        self.assertIsNone(shortfall(self.profile+line.replace('pairs=2560', 'pairs=2559'), 1, True))
        self.assertIsNone(shortfall(self.profile+line.replace('requested=-1', 'requested=2559'), 1, True))


class TestProbe(unittest.TestCase):
    def run_probe(self, log, *, code=0, cleanup_ok=True, check_only=False):
        events = []

        class Native:
            def __init__(self, _command, _name, _owner, path, _timeout):
                events.append('start')
                path.write_text(log)
                self.info = {'spec': '8'}
                self.p = SimpleNamespace(returncode=code, wait=lambda timeout: code)

            def ready(self, timeout):
                if code:
                    raise RuntimeError('native EOF before completion')

            def close(self, successful):
                events.append('QUIT' if successful else 'cleanup')

        @contextmanager
        def ownership(_args, _plan):
            events.append('own')
            clean = {}
            yield clean, object()
            clean['kfd_after'] = {'status': 'OWN_DEVICES_EMPTY' if cleanup_ok else 'STILL_HELD'}

        def need(ok, why):
            if not ok:
                raise RuntimeError(why)

        pins = {str(Path(path).resolve()): 'fixed' for path in (A.__file__, A.W.__file__)}
        profile = dict(binary='/exact-elf', args=['--max-context', '350000'], env={'profile': 'dual'})
        gate = SimpleNamespace(q=SimpleNamespace(Native=Native), command=lambda *args: args)
        runner = SimpleNamespace(admit=lambda a: (dict(pins=pins, image='pinned'), 'exact', gate, profile, []),
                                 sha=lambda path: 'fixed', need=need, ownership=ownership,
                                 write=lambda path, value: path.write_text(json.dumps(value)))
        with tempfile.TemporaryDirectory() as directory:
            parent = Path(directory)
            out = parent/'resident-dual-admission'
            argv = ['probe', '--plan', 'plan', '--plan-sha256', 'pinned', '--out', str(out),
                    '--lease-plan', str(parent/'lease')]
            if check_only:
                argv.append('--check-only')
            with patch.dict(sys.modules, {'run_dual': runner}), patch.object(sys, 'argv', argv), \
                    patch.dict('os.environ', {'QWEN4_LAB_NAME': 'qwen4-prefill-frontier-probe'}), redirect_stdout(io.StringIO()):
                if cleanup_ok:
                    result = main()
                else:
                    with self.assertRaisesRegex(RuntimeError, 'Cleanup KFD'):
                        main()
                    result = None
            report = json.loads((out/'receipt.private.json').read_text()) if out.exists() else None
        return result, events, report

    def test_ready_closes_without_generation(self):
        result, events, report = self.run_probe('\n'.join(sample()[:50])+'\nREADY 350000 stop\n')
        self.assertEqual((result, events, report['status'], report['inference_requests']),
                         (0, ['own', 'start', 'QUIT'], 'ADMITTED_STARTUP_ONLY', 0))

    def test_exact_refusal_and_failed_cleanup(self):
        log = TestShortfall.profile+TestShortfall.refusal
        result, events, report = self.run_probe(log, code=1)
        self.assertEqual((result, events, report['status']), (3, ['own', 'start', 'cleanup'], 'REJECTED_EXACT_CACHE_ROOM'))
        result, _, report = self.run_probe(log, code=1, cleanup_ok=False)
        self.assertEqual((result, report['status']), (None, 'INCONCLUSIVE'))

    def test_check_only_does_not_open_a_lease(self):
        self.assertEqual(self.run_probe('', check_only=True), (0, [], None))
