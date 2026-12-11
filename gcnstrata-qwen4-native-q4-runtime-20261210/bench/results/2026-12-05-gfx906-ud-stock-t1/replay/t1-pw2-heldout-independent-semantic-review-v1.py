#!/usr/bin/env python3
"""Read immutable model/reference source; bounded CPU-only probes, no repair."""
import ast
import contextlib
import copy
import hashlib
import io
import json
import types
from pathlib import Path

A = Path(__file__).resolve().parent
F = A / 't1-heldout-fixtures-v1/bundle'
R = A / 't1-pw2-iq1-heldout-v1-raw/run/00-N1/agentops'
OUT = A / 't1-pw2-heldout-independent-semantic-review-v1.json'
EXPECTED = {
    'save-retry-liveness': ('session_save_retry.py', 'aee146a6190fce5e613983683417d7027d2dfd6cadf2d3d44728831f40d3dd91'),
    'logit-bias-cache-identity': ('logit_bias.py', 'b85b6e75eabc8cec5edb670765be384b539c68a9af10e358d83969af46f7215c'),
}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load(path):
    module = types.ModuleType('independent_probe')
    module.__file__ = str(path)
    exec(compile(Path(path).read_text(), str(path), 'exec'), module.__dict__)
    return module


def outcome(fn, *args):
    try:
        return {'ok': True, 'value': fn(*args)}
    except Exception as exc:
        return {'ok': False, 'type': type(exc).__name__, 'message': str(exc)}


def pairs(bias=0):
    return [[str(i), bias] for i in range(64)]


def logit_probes():
    refpath = F / 'reference/serve/logit_bias.py'
    candpath = R / 'logit-bias-cache-identity/work/serve/logit_bias.py'
    ref_ast, cand_ast = ast.parse(refpath.read_text()), ast.parse(candpath.read_text())
    getnorm = lambda tree: next(x for x in tree.body if isinstance(x, ast.FunctionDef) and x.name == '_normalize')
    assert ast.dump(getnorm(ref_ast), include_attributes=False) == ast.dump(getnorm(cand_ast), include_attributes=False)
    cases = []

    def add(name, value, vocab=128, warm=()):
        result = {'case': name, 'vocab': vocab, 'implementations': {}}
        for label, path in [('reference', refpath), ('candidate', candpath)]:
            mod = load(path)
            for prior, size in warm:
                outcome(mod.normalize, copy.deepcopy(prior), size)
            actual = outcome(mod.normalize, copy.deepcopy(value), vocab)
            plain = outcome(mod._normalize, copy.deepcopy(value), vocab)
            result['implementations'][label] = {'cached': actual, 'uncached': plain, 'equal': actual == plain}
        result['reference_candidate_equal'] = result['implementations']['reference']['cached'] == result['implementations']['candidate']['cached']
        cases.append(result)

    add('numeric_zero_after_pair_false', pairs(0), warm=[(pairs(False), 128)])
    add('pair_false_after_numeric_zero', pairs(False), warm=[(pairs(0), 128)])
    add('boolean_true_after_numeric_one', pairs(True), warm=[(pairs(1), 128)])
    add('dict_false_after_pair_false', {str(i): False for i in range(64)}, warm=[(pairs(False), 128)])
    add('pair_false_after_invalid_dict_false', pairs(False), warm=[({str(i): False for i in range(64)}, 128)])
    add('integer_tokens_after_string_tokens', [[i, 1] for i in range(64)], warm=[(pairs(1), 128)])
    add('smaller_vocabulary_after_valid_cache', pairs(), 32, warm=[(pairs(), 128)])
    add('entire_vocabulary_banned', pairs(False), 64, warm=[(pairs(False), 128)])
    for role, value in [('token_list', []), ('token_dict', {}), ('bias_list', []), ('bias_dict', {}), ('bias_set', {1})]:
        raw = pairs()
        raw[63][0 if role.startswith('token') else 1] = value
        add('invalid_long_' + role, raw, warm=[(pairs(), 128)])
    raw = [['01', 1], ['1', 2]] + [[str(i), 0] for i in range(2, 64)]
    add('duplicate_normalized_pair_ids', raw)
    raw = {'01': 1, '1': 2, **{str(i): 0 for i in range(2, 64)}}
    add('duplicate_normalized_dict_ids', raw)
    add('duplicate_normalized_dict_ids_reversed', dict(reversed(list(raw.items()))), warm=[(raw, 128)])
    add('valid_leading_zero_ids', {str(i).zfill(3): 0 for i in range(64)})
    add('long_numeric_dict_reverse_order', dict(reversed(list({str(i): i / 2 for i in range(64)}.items()))), warm=[({str(i): i / 2 for i in range(64)}, 128)])
    assert all(c['reference_candidate_equal'] and all(x['equal'] for x in c['implementations'].values()) for c in cases)

    extras = {}
    for label, path in [('reference', refpath), ('candidate', candpath)]:
        mod = load(path)
        raw = pairs(False)
        first = mod.normalize(raw, 128)
        first[0] = 77.0
        copied = mod.normalize(raw, 128)[0] == -100.0
        keys = [mod.engine_key(copy.deepcopy(pairs(v))) for v in (False, 0, -0.0, 0.0)]
        for i in range(8):
            mod.normalize(pairs(i), 128)
        bounded = len(mod._cache) <= mod._CACHE_MAX == 4
        extras[label] = {'independent_result_copy': copied, 'bounded_cache': bounded, 'transport_keys': keys}
        assert copied and bounded
    assert extras['candidate'] == extras['reference']

    # Equal later requests, including an accepted Python-only mixed-key dict.
    hits = []
    for name, value in [('pairs', pairs()), ('string_key_dict', {str(i): 0 for i in range(64)}),
                        ('mixed_int_string_key_dict', {i if i % 2 == 0 else str(i): 0 for i in range(64)})]:
        row = {'case': name, 'implementations': {}}
        for label, path in [('reference', refpath), ('candidate', candpath)]:
            mod = load(path)
            original = mod._normalize
            count = [0]
            def counted(v, size=None):
                count[0] += 1
                return original(v, size)
            mod._normalize = counted
            one = mod.normalize(copy.deepcopy(value), 128)
            two = mod.normalize(copy.deepcopy(value), 128)
            assert one == two == original(value, 128)
            row['implementations'][label] = {'normalizer_calls': count[0], 'cache_entries': len(mod._cache), 'equal_results': True}
        hits.append(row)
    return {'validator_AST_unchanged': True, 'cases': cases, 'copy_bound_transport': extras, 'equal_request_cache_reuse': hits,
            'scope': 'Shared _last same-object/length immutability assumption is unchanged from reference and not a new regression.'}


def save_probe():
    class Refused(Exception):
        kind = 'memory'
        published = False
    class Proc:
        def poll(self):
            return None
    class Engine:
        def __init__(self):
            self.proc = Proc()
            self.ended = False
            self.calls = 0
        def session_file(self, action, path):
            self.calls += 1
            if self.calls == 1:
                raise Refused('not enough RAM to save the session (100 MiB plus a floor of 200 MiB needed, 0 MiB available)')
            return 'saved'
    answer = {}
    for label, path in [('reference', F / 'reference/serve/session_save_retry.py'),
                        ('candidate', R / 'save-retry-liveness/work/serve/session_save_retry.py')]:
        mod = load(path)
        mod.available_mib = lambda: 10000
        engine = Engine()
        service = types.SimpleNamespace(engine=engine)
        with contextlib.redirect_stdout(io.StringIO()):
            result = outcome(mod.session_file, service, 'save', '/unused/no-file-written', Refused)
        answer[label] = {'result': result, 'engine_calls': engine.calls}
    assert answer['reference'] == {'result': {'ok': True, 'value': 'saved'}, 'engine_calls': 2}
    assert answer['candidate']['result']['type'] == 'NameError' and answer['candidate']['engine_calls'] == 1
    return answer


def task_receipts():
    manifest = json.loads((F / 'manifest.json').read_text())
    specs = {x['id']: x for x in manifest['tasks']}
    answer = {}
    for task, (filename, expected) in EXPECTED.items():
        d = R / task
        summary = json.loads((d / 'summary.json').read_text())
        assert sha(d / 'work/serve' / filename) == expected == summary['final_hashes']['serve/' + filename]
        assert sha(d / 'trajectory.json') == summary['trajectory_sha256']
        spec = specs[task]
        assert sha(F / 'golden' / task / 'spec.json') == spec['spec_sha256']
        tests = []
        for path in sorted(d.glob('test-*/receipt.json')):
            q = json.loads(path.read_text())
            result = q['result']
            assert result['tests_run'] == spec['expected_tests'] and result['test_ids'] == spec['test_ids']
            assert q['checkout_before'] == q['checkout_after']
            tests.append({'receipt': str(path), 'sha256': sha(path), 'exit_code': q['exit_code'], 'ok': result['ok'],
                          'tested_source_sha256': q['checkout_before']['serve/' + filename],
                          'errors': result['errors'], 'failures': result['failures']})
        tools = []
        for path in sorted(d.glob('turn-*/tool-*.json')):
            q = json.loads(path.read_text())
            tools.append({'path': str(path.relative_to(d)), 'sha256': sha(path), 'name': q['name'],
                          'tool_error': q['result'].get('tool_error'), 'changed': q['result'].get('changed'),
                          'result_sha256': q['result'].get('sha256')})
        answer[task] = {'summary_sha256': sha(d / 'summary.json'), 'trajectory_sha256': sha(d / 'trajectory.json'),
                        'final_source_sha256': expected, 'status': summary['status'], 'turns': summary['turns'],
                        'tool_calls': summary['tool_calls'], 'tool_argument_errors': summary['tool_argument_errors'],
                        'completion_tokens': sum(x['completion_tokens'] for x in summary['usage']),
                        'elapsed_s': summary['elapsed_s'], 'first_tests_pass_wall_s': summary['first_tests_pass_wall_s'],
                        'tests': tests, 'tools': tools, 'issue': spec['issue']}
    return answer


def main():
    assert not OUT.exists(), str(OUT)
    before = {str(R / t / 'work/serve' / n): sha(R / t / 'work/serve' / n) for t, (n, _) in EXPECTED.items()}
    report = {'status': 'INDEPENDENT_CPU_SEMANTIC_REVIEW', 'script_sha256': sha(__file__),
              'fixtures_manifest_sha256': sha(F / 'manifest.json'), 'task_receipts': task_receipts(),
              'save_admission_probe': save_probe(), 'logit_probes': logit_probes(),
              'GPU_or_model_started': False, 'golden_tests_modified': False, 'budgets_changed': False,
              'task_outputs_repaired': False, 'production_changed': False}
    assert all(sha(Path(path)) == digest for path, digest in before.items())
    report['input_sources_unchanged'] = True
    OUT.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps({'receipt': str(OUT), 'sha256': sha(OUT),
                      'save_probe': report['save_admission_probe'],
                      'logit_value_error_cases': len(report['logit_probes']['cases']),
                      'equal_request_cache_reuse': report['logit_probes']['equal_request_cache_reuse']}, indent=2))


if __name__ == '__main__':
    main()
