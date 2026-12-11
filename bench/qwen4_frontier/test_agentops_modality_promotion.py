"""CPU boundary tests. No Strata, requests to a service, or GPU use."""
import copy
import hashlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / 'qwen4_decode'), str(HERE.parents[1] / 'tools/agentops')]
import agentops_modality_promotion as P
import modality_images_bank_witness as M
import protocol
import vision_observed_probe as V
from test_modality_images_bank_witness import fixture, select


def plan():
    return {'kind': P.KIND, 'modality_implementation': P.IMPLEMENTATION,
            'identity': dict(P.TARGET), 'before': {'source_commit': P.SELECTED['source_commit'],
                'binary': {'sha256': P.SELECTED['elf_sha256']}, 'config': {'sha256': P.SELECTED['config_sha256']}},
            'numerical_transition': copy.deepcopy(P.TRANSITION), 'thresholds': dict(P.phase.THRESHOLDS),
            'own_replay_contract': copy.deepcopy(P.phase.N.ADAPTIVE_REPLAY_CONTRACT),
            'files': {**P.TOOL_PINS, **dict.fromkeys(('agentops_modality_promotion.py', 'agentops_numerical_promotion.py',
                'agentops_numerical_policy.py', 'agentops_http_candidate.py', 'identity.json', 'candidate.json',
                'production.compose.yaml', 'before.compose.yaml', 'mtp1207-alternate.compose.yaml',
                'modality-release-closure.json', 'modality-release-closure-root-review.json'), '0' * 64)}}


def raw(rows):
    return ('\n'.join(rows) + '\n').encode()


class InstalledModality(unittest.TestCase):
    def test_exact_kind_identity_and_tool_pins(self):
        P.transition(plan())
        for change in (lambda p: p.update(kind=P.phase.KIND), lambda p: p.update(numerical_transition=P.phase.TRANSITION),
                       lambda p: p.update(modality_implementation='repacking'),
                       lambda p: p['identity'].update(elf_sha256='c7309731' + '0' * 56),
                       lambda p: p['before']['config'].update(sha256='f' * 64),
                       lambda p: p.update(alternate_mtp1207={}),
                       lambda p: p['thresholds'].update(max_ttcr_ratio=2.),
                       lambda p: p['files'].pop('modality-release-closure-root-review.json'),
                       lambda p: p['files'].update({'vision_observed_probe.py': '0' * 64})):
            bad = plan()
            change(bad)
            with self.assertRaises(RuntimeError):
                P.transition(bad)
        for name in ('modality_bank_witness.py', 'modality_images_bank_witness.py', 'vision_observed_probe.py'):
            self.assertEqual(P.sha(HERE.parent / 'qwen4_decode' / name), P.TOOL_PINS[name])

    def test_qualified_http_tools_cannot_be_replaced(self):
        doc = plan()
        for name in ('agentops_spec_policy.py', 'agentops_kernel_policy.py', 'agentops_head_policy.py',
                     'agentops_hc_bank_witness.py'):
            doc['files'][name] = 'a' * 64
        doc['locks'] = [{'fd': 8, 'path': '/owner/a'}, {'fd': 9, 'path': '/owner/b'}]
        manifest = {'files': dict(doc['files']), 'recipe': {'locks': copy.deepcopy(doc['locks'])}}
        P.qualified_tools(doc, manifest)
        manifest['files']['agentops_numerical_policy.py'] = 'f' * 64
        with self.assertRaises(RuntimeError):
            P.qualified_tools(doc, manifest)

    def test_original_mtp_runtime_is_preserved_in_its_own_descriptor(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / 'configs').mkdir()
            config = root / 'configs/mtp.json'
            config.write_text(json.dumps({'exe': '/qualified-strata', 'env': {}}))
            elf = root / 'original-strata'
            elf.write_bytes(b'old selection')
            before = root / 'before.compose.yaml'
            before.write_text('command: [--config, /src/configs/selected.json]\n' + str(elf) + ':/qualified-strata:ro\n')
            descriptor = root / 'mtp1207-alternate.compose.yaml'
            descriptor.write_text(before.read_text().replace('selected.json', 'mtp.json'))
            selected = {'alternate_mtp1207': {'status': 'SUPPORTED_MTP1207_ALTERNATE_ADMITTED',
                        'same_head_state_and_capacity_pass': True, 'source_commit': P.SELECTED['source_commit'],
                        'elf_sha256': P.sha(elf), 'installed_profile': str(config), 'profile_sha256': P.sha(config),
                        'installed_files': {str(elf): P.sha(elf)}}}
            (root / 'selected-qualification.private.json').write_text(json.dumps(selected))
            doc = {'before': {'source_commit': P.SELECTED['source_commit'], 'project_directory': str(root),
                    'binary': {'path': str(elf), 'sha256': P.sha(elf)}, 'compose': {'sha256': P.sha(before)},
                    'config': {'container_path': '/src/configs/selected.json'}},
                    'before_mounts': {'/qualified-strata': [str(elf), False]},
                    'installed_mounts': {'/qualified-strata': [str(root / 'candidate'), False]},
                    'destinations': {'release': str(root / 'release')},
                    'preserved_alternate_mtp1207': {'profile': {'path': str(config), 'sha256': P.sha(config),
                            'container_alias': '/src/configs/mtp.json'}, 'compose_sha256': P.sha(descriptor)}}
            self.assertEqual(P.preserved_alternate(doc, root)['elf_sha256'], P.sha(elf))
            # Even with a new hash, binding the alternate to the new ELF is forbidden.
            descriptor.write_text(descriptor.read_text().replace(str(elf), str(root / 'candidate')))
            doc['preserved_alternate_mtp1207']['compose_sha256'] = P.sha(descriptor)
            with self.assertRaisesRegex(RuntimeError, 'change only the original selected config'):
                P.preserved_alternate(doc, root)

    def test_release_cannot_consume_unreviewed_evidence(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            path = root / 'modality-release-closure.json'
            path.write_text(json.dumps({'status': 'PASS_R16_MODALITY_RELEASE_GATES_FROM_RAW',
                                        'original_receipts_unchanged': True}))
            (root / 'modality-release-closure-root-review.json').write_text(json.dumps({
                'status': 'PASS_SOURCE_REVIEW_AND_EXACT_INDEPENDENT_RAW_RECOMPUTE',
                'closure_sha256': '0' * 64, 'gpu_execution': False, 'service_actions': False}))
            with self.assertRaisesRegex(RuntimeError, 'Independent exact raw closure'):
                P.release_evidence(plan(), root, M, V, None, None)

    def stages(self):
        rows = fixture()
        first = select(rows, 'REQUEST', generation=0)
        rows.insert(first, rows[first])              # two installed phase-only text requests
        indexes = [first, first + 2, select(rows, 'REQUEST', generation=1) + 1, len(rows)]
        return [raw(rows[:n]) for n in indexes], M.parse(raw(rows).decode())['banks']

    def test_exact_stages_and_return_bank_match_own_hardware(self):
        history, banks = self.stages()
        prev = None
        for i, stage in enumerate(('startup', 'text', 'vision', 'return')):
            w = P.bank_scope(M, history[i], stage, 2, banks, prev)
            self.assertEqual(len(w['requests']), (0, 2, 3, 4)[i])
            prev = history[i]
        self.assertEqual(w['banks'][2][0]['full_payload_fnv'], w['banks'][0][0]['full_payload_fnv'])
        with self.assertRaisesRegex(RuntimeError, 'inventory or qualified payload'):
            P.bank_scope(M, history[2], 'return', 2, banks)
        wrong = copy.deepcopy(banks)
        wrong[1][10]['full_payload_fnv'] = 'f' * 16
        with self.assertRaisesRegex(RuntimeError, 'qualified payload'):
            P.bank_scope(M, history[3], 'return', 2, wrong)
        with self.assertRaisesRegex(RuntimeError, 'replaced or truncated'):
            # Both inputs parse as valid, but the latest must extend the prior snapshot.
            mutated = history[3].replace(b'host_ms=9.123456', b'host_ms=8.123456', 1)
            P.bank_scope(M, mutated, 'return', 2, banks, history[2])
        with self.assertRaisesRegex(RuntimeError, 'prior joined-owner proof'):
            removed = b'\n'.join(x for x in history[3].splitlines() if not
                x.startswith(b'QWEN4_MODALITY_REBIND_OWNER generation=2 dev=0 '))
            P.bank_scope(M, removed, 'return', 2, banks, history[2])
        with self.assertRaisesRegex(RuntimeError, 'triggering image/prefix decision'):
            wrong_return = history[3].replace(b'images=0 compatible_prefix=0\n', b'images=0 compatible_prefix=1\n')
            P.bank_scope(M, wrong_return, 'return', 2, banks)

    def test_return_is_the_exact_first_cold_text_request(self):
        first = {'request': {'messages': [{'role': 'user', 'content': 'matched first request'}]},
                 'expected_observation': {'reused_tokens': 0}}
        pkg = {'rows': [copy.deepcopy(first), {'unrelated': 'second'}], 'tasks': {'retained': 'task'}}
        self.assertEqual(P.return_package(pkg), {**pkg, 'rows': [first]})
        pkg['rows'][0]['request']['messages'][0]['content'] = [{'type': 'image_url'}]
        with self.assertRaises(RuntimeError):
            P.return_package(pkg)

    def test_full_transition_time_is_required_in_both_clocks(self):
        self.assertEqual(P.charged({'ms': 1.5}, {'prefill_ms': 2, 'http_s': .003})['transition_ms'], 1.5)
        for obs in ({'prefill_ms': 5, 'http_s': .001}, {'prefill_ms': 1, 'http_s': .005},
                    {'prefill_ms': float('nan'), 'http_s': .1}):
            with self.subTest(obs=obs), self.assertRaisesRegex(RuntimeError, 'not charged'):
                P.charged({'ms': 2}, obs)

    def test_installed_fixed32_reparses_evidence_after_text(self):
        # The real R15 wire SHA is checked in production. In this synthetic
        # fixture use fake image bytes and the unchanged parser/predicate.
        fixture_png = b'cpu synthetic png placeholder'
        model = 'fixture'
        with tempfile.TemporaryDirectory() as td, patch.object(V, 'FIXTURE_SHA256', hashlib.sha256(fixture_png).hexdigest()):
            directory = Path(td)
            (directory / 'red224.png').write_bytes(fixture_png)
            wire = protocol.encoded(V.fixed_request(model, fixture_png))
            (directory / 'request-body.json').write_bytes(wire)
            wire_hash = hashlib.sha256(wire).hexdigest()
            event = {'model': model, 'choices': [{'index': 0, 'delta': {'content': 'Red.'}, 'finish_reason': 'length'}],
                     'usage': {'prompt_tokens': 91, 'completion_tokens': 32},
                     'timings': {'prompt_ms': 4000, 'prompt_n': 91, 'cache_n': 0, 'predicted_ms': 100}}
            sse = b'data: ' + json.dumps(event).encode() + b'\n\ndata: [DONE]\n\n'
            (directory / 'response.sse').write_bytes(sse)
            response = protocol.parse_sse(io.BytesIO(sse), lambda: .2)
            response.update(request_sha256=wire_hash, http_s=4.2)
            before = {'totals': {'requests': 2}, 'engine': {}}
            after = {'totals': {'requests': 3}, 'engine': {}, 'requests': [{'prompt_read': 91, 'reused': 0,
                     'engine_generated': 32, 'output_tokens': 32, 'ram_blobs': 0, 'file_blobs': 0}]}
            obs = protocol.observe_turn(response, before, after)
            def save(name, value):
                (directory / (name + '.private.json')).write_text(json.dumps(value))
            save('response', response)
            save('metrics-before', before)
            save('metrics-after', after)
            save('health', {'loaded': True, 'api_key': True, 'images': True})
            save('observation', obs)
            save('result', {'schema': 'qwen4.observed-red224.v1', 'status': 'PASS', 'max_tokens': 32,
                'fixture_sha256': V.FIXTURE_SHA256,
                'original_color_predicate_passed': True, 'no_expert_streaming': True, 'observation': obs,
                'request_wire_sha256': wire_hash, 'finish_reason': response['finish_reason'],
                'response_sha256': P.sha(directory / 'response.private.json'), 'raw_sse_sha256': P.sha(directory / 'response.sse')})
            with patch.object(P, 'WIRE_SHA', wire_hash):
                check = lambda n: P.fixed32(V, protocol, directory, directory, model, n, {'ms': 3900})
                self.assertEqual(check(2)['status'], 'PASS')
                with self.assertRaisesRegex(RuntimeError, 'history/health differs'):
                    check(0)
                (directory / 'response.sse').write_bytes(sse.replace(b'Red.', b'Blue.'))
                with self.assertRaisesRegex(RuntimeError, 'SSE differs'):
                    check(2)


if __name__ == '__main__':
    unittest.main()
