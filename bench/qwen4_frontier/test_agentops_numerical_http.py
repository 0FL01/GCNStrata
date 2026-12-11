"""Numerical quality permits new answers, never altered inputs or lost work."""
import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import agentops_http_container as C
import agentops_numerical_policy as N


def aggregate(rows):
    return {key: sum(row[key] for row in rows) for key in ('engine_generated', 'fresh_tokens', 'decode_ms')}


def fixture():
    request = {'model': 'synthetic', 'max_tokens': 10}
    frozen = {'task_id': 'synthetic', 'index': 1, 'request': request,
              'request_sha256': N.S.digest(N.S.encoded(request)),
              'expected_usage': {'prompt_tokens': 7},
              'expected_message': {'role': 'assistant', 'content': 'old'},
              'expected_observation': {'finish_reason': 'stop'}}
    package = {'rows': [frozen]}
    history = {'prompt_read': 7, 'prompt_total': 7, 'reused': 0, 'engine_generated': 6,
               'output_tokens': 6, 'drafts_offered': 4, 'drafts_accepted': 2}
    row = {'task_id': 'synthetic', 'index': 1, 'request_sha256': frozen['request_sha256'],
           'input_ids_sha256': 'a' * 64, 'fresh_tokens': 7, 'reused_tokens': 0,
           'engine_generated': 6, 'output_tokens': 6, 'draft_offered': 4, 'draft_accepted': 2,
           'decode_ms': 10.0, 'prefill_ms': 3.0, 'http_s': .02, 'ttft_s': .005,
           'application_exact': False, 'usage_exact': False, 'counters_exact': False, 'history': history}
    run = {'kind': 'agentops-replay', 'status': 'MISMATCH', 'implementation_sha256': 'b' * 64,
           'tasks': {'synthetic': 'c' * 64}, 'sampling': {'seed': 1234}, 'limits': {'max_tokens': 10},
           'package_sha256': N.S.digest(package), 'runtime_policy': {'spec': 8, 'context': 350000},
           'input_witness_sha256': 'd' * 64, 'rows': [row], 'totals': aggregate([row])}
    response = {'request_sha256': frozen['request_sha256'], 'model': 'synthetic', 'finish_reason': 'tool_calls',
                'message': {'role': 'assistant', 'content': 'different'},
                'usage': {'completion_tokens': 6, 'prompt_tokens': 7, 'total_tokens': 13,
                          'prompt_tokens_details': {'cached_tokens': 0}},
                'timings': {'prompt_n': 7, 'cache_n': 0, 'predicted_n': 6, 'draft_n': 4,
                            'draft_n_accepted': 2, 'predicted_ms': 10.0, 'prompt_ms': 3.0},
                'http_s': .02, 'ttft_s': .005}
    before = copy.deepcopy(run)
    before['rows'][0].update(engine_generated=5, output_tokens=5)
    before['rows'][0]['history'].update(engine_generated=5, output_tokens=5)
    before['totals'] = aggregate(before['rows'])
    return before, run, package, response


class NumericalHTTP(unittest.TestCase):
    def compare(self, values):
        before, after, package, response = values
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            (path / 'response-0001.json').write_text(json.dumps(response))
            return N.http_replay_compare(before, after, package, path, lambda x: x, aggregate)

    def test_new_answer_and_generated_count_are_diagnostic_only(self):
        result = self.compare(fixture())
        self.assertEqual(result['status'], 'NUMERICAL_INPUT_AND_ACCOUNTING_PASS')
        self.assertFalse(result['rows'][0]['old_message_equal_diagnostic'])
        self.assertFalse(result['rows'][0]['old_finish_equal_diagnostic'])
        self.assertFalse(result['rows'][0]['old_generated_work_equal_diagnostic'])
        self.assertEqual(result['raw_harness_status'], 'MISMATCH')
        self.assertFalse(result['promotion_qualified'])
        self.assertIsNone(result['semantic_success'])

    def test_wrong_input_cache_raw_counter_and_timing_rejected(self):
        mutations = [lambda x: x[1]['rows'][0].update(input_ids_sha256='e' * 64),
                     lambda x: x[1]['rows'][0].update(fresh_tokens=6),
                     lambda x: x[1]['rows'][0].update(reused_tokens=1),
                     lambda x: x[3]['timings'].update(predicted_n=7),
                     lambda x: x[3]['usage'].update(total_tokens=99),
                     lambda x: x[1]['rows'][0].update(decode_ms=float('nan')),
                     lambda x: x[3].update(ttft_s=.01),
                     lambda x: x[3].update(request_sha256='f' * 64),
                     lambda x: x[3].update(finish_reason='cancel'),
                     lambda x: x[1].update(status='PASS')]
        for mutate in mutations:
            with self.subTest(mutation=mutate):
                data = fixture(); mutate(data)
                with self.assertRaises(RuntimeError): self.compare(data)

    def test_same_input_cannot_spend_a_larger_budget(self):
        data = fixture()
        row, response = data[1]['rows'][0], data[3]
        row.update(engine_generated=11, output_tokens=11)
        row['history'].update(engine_generated=11, output_tokens=11)
        response['timings']['predicted_n'] = 11
        response['usage'].update(completion_tokens=11, total_tokens=18)
        with self.assertRaisesRegex(RuntimeError, 'budget'): self.compare(data)

    def test_only_named_numeric_environment_can_be_removed(self):
        base = {'STRATA_Q4_MICROPIPE': '4', 'STRATA_DFLASH2_T': '0'}
        for dot in ('dot4', 'dot8'):
            delta = {N.CONTROL: dot}
            self.assertEqual(C.normalize_reference_environment(dict(base, **delta), delta, base, N.PROFILE), base)
        for delta in ({N.CONTROL: 'fast'}, {N.CONTROL: 'dot4', 'STRATA_OTHER': '1'}):
            with self.assertRaises(RuntimeError):
                C.normalize_reference_environment(dict(base, **delta), delta, base, N.PROFILE)

    def test_own_state_gate_rejects_old_target_and_incomplete_banks(self):
        prod = {'source_commit': 'a' * 40, 'binary': {'sha256': 'b' * 64}, 'config': {'sha256': 'c' * 64}}
        cand = {'source_commit': 'd' * 40, 'binary': {'sha256': 'e' * 64}, 'config': {'sha256': 'f' * 64},
                'numerical_transition': {'kind': N.PROFILE, 'environment_delta': {N.CONTROL: 'dot4'}}}
        plan = {'schema': N.NATIVE_SCHEMA, 'numerical_transition': cand['numerical_transition'], 'policy': {}, 'mounts': {}}
        for role, value in (('reference', prod), ('candidate', cand)):
            plan[role] = {'source_commit': value['source_commit'], 'elf_sha256': value['binary']['sha256'],
                          'config_sha256': value['config']['sha256'], 'drafter': 'dflash2', 'spec': 8}
        banks = {'resident_experts': 10240, 'packed_experts': 6144, 'extra_bytes': 3221225472,
                 'full_byte_readback': True, 'layers': {str(i): {} for i in range(40)}}
        gate = {'status': 'NUMERICAL_OWN_TARGET_STATE_AND_ROLLBACK_PASS', 'production_selected': False,
                'promotion_qualified': False, 'identity': {'mode': 'state', 'plan': plan},
                'arms': [{'arm': arm, 'checks': {'numerical_resident_banks': copy.deepcopy(banks)}}
                         for arm in ('reference', 'candidate', 'forced-reject')]}
        with patch.object(N.S, 'state_policy_matches', return_value=True):
            N.http_state_gate(gate, prod, cand, {})
            for mutation in ('status', 'reference', 'banks'):
                bad = copy.deepcopy(gate)
                if mutation == 'status': bad['status'] = 'TARGET_STATE_AND_ROLLBACK_PASS'
                elif mutation == 'reference': bad['identity']['plan']['reference']['elf_sha256'] = '0' * 64
                else: bad['arms'][0]['checks']['numerical_resident_banks']['packed_experts'] = 0
                with self.assertRaises(RuntimeError): N.http_state_gate(bad, prod, cand, {})


    def test_w4a4_control_normalization_is_distinct(self):
        base = {'STRATA_Q4_MICROPIPE': '4', 'STRATA_DFLASH2_T': '0'}
        delta = {N.W4A4_CONTROL: '1'}
        self.assertEqual(C.normalize_reference_environment(dict(base, **delta), delta, base, N.W4A4_PROFILE), base)
        for changed in ({N.W4A4_CONTROL: '0'}, {N.W4A4_CONTROL: '1', N.CONTROL: 'dot8'}):
            with self.assertRaises(RuntimeError):
                C.normalize_reference_environment(dict(base, **changed), changed, base, N.W4A4_PROFILE)

    def test_own_replay_checks_frozen_new_response_not_only_reported_pass(self):
        _, run, package, response = fixture()
        run['status'] = 'PASS'
        run['rows'][0].update(application_exact=True, usage_exact=True, counters_exact=True)
        frozen = package['rows'][0]
        frozen.update(expected_message=response['message'], expected_usage=response['usage'])
        frozen['expected_observation'] = dict(run['rows'][0], finish_reason=response['finish_reason'])
        run['package_sha256'] = N.S.digest(package)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory); raw = path / 'response-0001.json'
            raw.write_text(json.dumps(response))
            proof = N.http_own_replay(run, package, path, lambda x: x, aggregate, N.W4A4_PROFILE)
            self.assertEqual(proof['status'], 'OWN_NUMERICAL_HTTP_REPLAY_EXACT')
            response['message'] = {'role': 'assistant', 'content': 'changed despite PASS'}
            raw.write_text(json.dumps(response))
            with self.assertRaises(RuntimeError):
                N.http_own_replay(run, package, path, lambda x: x, aggregate, N.W4A4_PROFILE)


    def test_g16_http_control_cannot_be_mistaken_for_per32(self):
        base = {'STRATA_Q4_MICROPIPE': '4', 'STRATA_DFLASH2_T': '0'}
        delta = {N.W4A4_CONTROL: 'g16'}
        self.assertEqual(C.normalize_reference_environment(dict(base, **delta), delta, base, N.W4A4_G16_PROFILE), base)
        with self.assertRaises(RuntimeError):
            C.normalize_reference_environment(dict(base, **delta), delta, base, N.W4A4_PROFILE)
        with self.assertRaises(RuntimeError):
            C.normalize_reference_environment(dict(base, **{N.W4A4_CONTROL: '1'}),
                                              {N.W4A4_CONTROL: '1'}, base, N.W4A4_G16_PROFILE)

    def test_phase_http_control_and_closed_set_match_admission(self):
        self.assertEqual(C.W4A4_CONTROLS, N.W4A4_CONTROLS)
        base = {'STRATA_Q4_MICROPIPE': '4', 'STRATA_DFLASH2_T': '0'}
        for profile, control in ((N.W4A4_COEFF16_PROFILE, 'g16-g32pp-coeff16'),
                                 (N.W4A4_FRONT32_PROFILE, 'g16-g32pp-front32'),
                                 (N.W4A4_FRONT32_COEFF16_PROFILE, 'g16-g32pp-front32-coeff16')):
            delta = {N.W4A4_CONTROL: control}
            self.assertEqual(C.normalize_reference_environment(dict(base, **delta), delta, base, profile), base)
            for other in (N.W4A4_PHASE_PROFILE, N.W4A4_COEFF16_PROFILE, N.W4A4_FRONT32_PROFILE, N.W4A4_FRONT32_COEFF16_PROFILE):
                if other != profile:
                    with self.assertRaises(RuntimeError):
                        C.normalize_reference_environment(dict(base, **delta), delta, base, other)
        delta = {N.W4A4_CONTROL: 'g16-g32pp'}
        self.assertEqual(C.normalize_reference_environment(dict(base, **delta), delta, base, N.W4A4_PHASE_PROFILE), base)
        for profile, control in ((N.W4A4_PROFILE, '1'), (N.W4A4_G16_PROFILE, 'g16')):
            with self.assertRaises(RuntimeError):
                C.normalize_reference_environment(dict(base, **delta), delta, base, profile)
            old_delta = {N.W4A4_CONTROL: control}
            with self.assertRaises(RuntimeError):
                C.normalize_reference_environment(dict(base, **old_delta), old_delta, base, N.W4A4_PHASE_PROFILE)

    def own_fixture(self):
        _, run, package, response = fixture()
        run['status'] = 'PASS'
        run['rows'][0].update(application_exact=True, usage_exact=True, counters_exact=True)
        package['rows'][0].update(expected_message=copy.deepcopy(response['message']),
                                  expected_usage=copy.deepcopy(response['usage']),
                                  expected_observation=copy.deepcopy(dict(run['rows'][0], finish_reason=response['finish_reason'])))
        run['package_sha256'] = N.S.digest(package)
        return run, package, response

    def own_compare(self, values, contract=None):
        run, package, response = values
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            (path / 'response-0001.json').write_text(json.dumps(response))
            return N.http_own_replay(run, package, path, lambda x: x, aggregate, N.W4A4_PROFILE, contract)

    def test_explicit_adaptive_contract_retains_raw_mismatch_and_measured_work(self):
        values = self.own_fixture(); run, package, response = values
        run['status'] = 'MISMATCH'
        row = run['rows'][0]; row.update(draft_offered=5, draft_accepted=3, counters_exact=False)
        row['history'].update(drafts_offered=5, drafts_accepted=3)
        response['timings'].update(draft_n=5, draft_n_accepted=3)
        with self.assertRaises(RuntimeError): self.own_compare(values)
        proof = self.own_compare(values, N.ADAPTIVE_REPLAY_CONTRACT)
        self.assertEqual(proof['status'], 'OWN_NUMERICAL_HTTP_RESULT_EXACT_ADAPTIVE_WORK_VALID')
        self.assertEqual(proof['raw_harness_status'], 'MISMATCH')
        self.assertEqual(proof['changed_draft_rows'], 1)
        self.assertEqual(proof['draft_work_rows'][0]['live']['draft_offered'], 4)
        self.assertEqual(proof['draft_work_rows'][0]['replay']['draft_offered'], 5)
        self.assertEqual(run['status'], 'MISMATCH')

    def test_adaptive_contract_cannot_change_results_committed_work_or_hide_bad_counts(self):
        mutations = [lambda x: x[2].update(message={'role': 'assistant', 'content': 'changed'}),
                     lambda x: x[2].update(finish_reason='stop'),
                     lambda x: x[0]['rows'][0].update(engine_generated=7),
                     lambda x: x[0]['rows'][0].update(fresh_tokens=6),
                     lambda x: x[0]['rows'][0].update(draft_accepted=5),
                     lambda x: x[2]['usage'].update(completion_tokens=7),
                     lambda x: x[0]['rows'][0].update(counters_exact=False)]
        for mutate in mutations:
            with self.subTest(mutation=mutate):
                values = self.own_fixture(); mutate(values)
                with self.assertRaises(RuntimeError): self.own_compare(values, N.ADAPTIVE_REPLAY_CONTRACT)

    def test_adaptive_contract_must_be_named_in_full(self):
        bad = copy.deepcopy(N.ADAPTIVE_REPLAY_CONTRACT)
        bad['exact'].remove('engine_generated')
        with self.assertRaisesRegex(RuntimeError, 'Unknown'):
            self.own_compare(self.own_fixture(), bad)


    def inserted_output_fixture(self):
        # Scalar accounting values from retained R11/044 cache-audit turn2.
        # No private task, request content or model answer is copied.
        run, package, response = self.own_fixture()
        frozen = package['rows'][0]; row = run['rows'][0]
        frozen['request']['max_tokens'] = 6144
        frozen['request_sha256'] = N.S.digest(N.S.encoded(frozen['request']))
        row.update(request_sha256=frozen['request_sha256'], fresh_tokens=1280,
                   engine_generated=3120, output_tokens=3138, decode_ms=25374.8,
                   prefill_ms=3824.5, http_s=29.450569388922304, ttft_s=1.4564881999976933,
                   draft_offered=2967, draft_accepted=2142)
        row['history'].update(prompt_read=1280, prompt_total=1280, engine_generated=3120,
                              output_tokens=3138, drafts_offered=2967, drafts_accepted=2142)
        response.update(request_sha256=frozen['request_sha256'], http_s=row['http_s'], ttft_s=row['ttft_s'])
        response['usage'].update(prompt_tokens=1280, completion_tokens=3138, total_tokens=4418)
        response['timings'].update(prompt_n=1280, predicted_n=3138, predicted_ms=25374.8,
                                   prompt_ms=3824.5, draft_n=2967, draft_n_accepted=2142,
                                   predicted_per_second=123.0, predicted_per_token_ms=8.133)
        frozen.update(expected_usage=copy.deepcopy(response['usage']),
                      expected_observation=copy.deepcopy(dict(row, finish_reason=response['finish_reason'])))
        run['totals'] = aggregate(run['rows']); run['package_sha256'] = N.S.digest(package)
        return run, package, response

    def test_inserted_frontend_tokens_do_not_inflate_native_generated_work(self):
        values = self.inserted_output_fixture()
        proof = self.own_compare(values)
        self.assertEqual(proof['status'], 'OWN_NUMERICAL_HTTP_REPLAY_EXACT')
        self.assertEqual(proof['accounting_contract'], 'api-output-and-native-done-segments-v1')
        self.assertEqual(proof['totals']['engine_generated'], 3120)
        self.assertGreater(values[2]['usage']['completion_tokens'], proof['totals']['engine_generated'])

    def test_visible_output_and_native_work_each_keep_the_declared_budget(self):
        for field in ('output_tokens', 'engine_generated'):
            with self.subTest(field=field):
                values = self.inserted_output_fixture(); run, package, response = values
                row = run['rows'][0]; row[field] = 6145; row['history'][field] = 6145
                if field == 'output_tokens':
                    response['usage'].update(completion_tokens=6145, total_tokens=7425)
                    response['timings']['predicted_n'] = 6145
                with self.assertRaisesRegex(RuntimeError, 'budget'):
                    N.http_raw_accounting(row, response, package['rows'][0]['request'])

    def test_reported_rate_uses_native_work_not_frontend_insertions(self):
        for key, wrong in [('predicted_per_second', round(1000 * 3138 / 25374.8, 1)),
                           ('predicted_per_token_ms', round(25374.8 / 3138, 3))]:
            with self.subTest(key=key):
                values = self.inserted_output_fixture(); values[2]['timings'][key] = wrong
                with self.assertRaisesRegex(RuntimeError, 'native rate'):
                    self.own_compare(values)

    def test_frontend_early_length_is_not_an_assertion_of_native_cap_exhaustion(self):
        run, package, response = self.inserted_output_fixture()
        response['finish_reason'] = 'length'
        package['rows'][0]['expected_observation']['finish_reason'] = 'length'
        run['package_sha256'] = N.S.digest(package)
        self.assertEqual(self.own_compare((run, package, response))['status'], 'OWN_NUMERICAL_HTTP_REPLAY_EXACT')


if __name__ == '__main__': unittest.main()
