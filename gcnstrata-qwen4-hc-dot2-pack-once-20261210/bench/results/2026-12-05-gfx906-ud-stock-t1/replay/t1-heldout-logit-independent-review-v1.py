#!/usr/bin/env python3
"""Read exact heldout output/reference; reproduce contract differences without editing either.

This is a post-run independent review probe. It does not replace, add to or relabel
the frozen golden tests, invoke the model, or grant additional model turns.
"""
from pathlib import Path
import argparse
import hashlib
import importlib.util
import json
import sys
import traceback

A = Path(__file__).resolve().parent
FINAL = A / 't1-roleview-i15-heldout-v1-raw/run/00-N1/agentops/logit-bias-cache-identity/work/serve/logit_bias.py'
REFERENCE = A / 't1-heldout-fixtures-v1/bundle/reference/serve/logit_bias.py'
FINAL_SHA = '0861c8468a338dfb0845fe608d4ec928d43744406a0fe0bd8e41cc527754c63e'
REFERENCE_SHA = '1cff46f6ac1c58790adb76572670aecc35e4846eda561e995a6561aed0bc1292'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def reset(module):
    module._cache.clear()
    module._last = None


def outcome(function):
    try:
        value = function()
        return dict(status='return', size=len(value), value=value)
    except Exception as exc:
        return dict(status='raise', exception=type(exc).__name__, message=str(exc),
                    traceback=traceback.format_exc())


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--out', type=Path)
    args = cli.parse_args()
    assert not sys.flags.optimize and sys.dont_write_bytecode
    assert sha(FINAL) == FINAL_SHA and sha(REFERENCE) == REFERENCE_SHA
    candidate, reference = load('heldout_observed_logit', FINAL), load('heldout_frozen_logit', REFERENCE)
    rows = []
    for label, bad in [
            ('nested_list_token', [[0], 0]),
            ('nested_list_bias', [0, []]),
            ('nested_dict_bias', [0, {}])]:
        for size in (63, 64):
            value = [bad] + [[i, 0] for i in range(1, size)]
            reset(candidate)
            reset(reference)
            row = dict(case=label, length=size,
                       uncached=outcome(lambda: candidate._normalize(value, 1000)),
                       reference=outcome(lambda: reference.normalize(value, 1000)),
                       candidate=outcome(lambda: candidate.normalize(value, 1000)))
            assert row['uncached']['exception'] == row['reference']['exception'] == 'ValueError'
            assert row['candidate']['exception'] == ('TypeError' if size == 64 else 'ValueError')
            rows.append(row)
    # Both are valid JSON data structures. False is permitted only in pair lists.
    valid = [[str(i), False] for i in range(64)]
    invalid = {str(i): False for i in range(64)}
    reset(candidate)
    reset(reference)
    cold = outcome(lambda: candidate.normalize(invalid, 1000))
    assert cold['exception'] == 'ValueError'
    assert candidate.normalize(valid, 1000) == reference.normalize(valid, 1000)
    row = dict(case='valid_pair_list_false_warms_invalid_dict_false', length=64,
               invalid_dict_cold_candidate=cold,
               uncached=outcome(lambda: candidate._normalize(invalid, 1000)),
               reference=outcome(lambda: reference.normalize(invalid, 1000)),
               candidate=outcome(lambda: candidate.normalize(invalid, 1000)))
    assert row['uncached']['exception'] == row['reference']['exception'] == 'ValueError'
    assert row['candidate']['status'] == 'return' and set(row['candidate']['value'].values()) == {-100.0}
    rows.append(row)
    # Secondary accepted-input difference: record transport, without inventing
    # an effect on native logits or model quality.
    reset(candidate)
    reset(reference)
    negative, positive = [[i, -0.0] for i in range(64)], [[i, 0.0] for i in range(64)]
    candidate.engine_key(negative)
    reference.engine_key(negative)
    row = dict(case='negative_zero_warms_positive_zero',
               reference=outcome(lambda: reference.engine_key(positive)),
               candidate=outcome(lambda: candidate.engine_key(positive)),
               native_numerical_effect_claimed=False)
    assert row['reference']['value'] != row['candidate']['value']
    rows.append(row)
    bundle_path = A / 't1-heldout-fixtures-v1/bundle/manifest.json'
    bundle = json.loads(bundle_path.read_text())
    task = next(t for t in bundle['tasks'] if t['id'] == 'logit-bias-cache-identity')
    # Resolve against the actual immutable manifest rather than guessing a new test layout.
    packet = json.loads((A / 't1-heldout-fixtures-v1/manifest.json').read_text())
    test_paths = {name: digest for name, digest in packet['files'].items()
                  if '/golden/' in '/' + name and name.endswith('/serve/test_logit_bias.py')}
    assert len(test_paths) == 1
    for name, digest in test_paths.items():
        assert sha(A / 't1-heldout-fixtures-v1' / name) == digest
    task_dir = FINAL.parents[2]
    summary = json.loads((task_dir / 'summary.json').read_text())
    assert summary['status'] == 'passed' and summary['tool_argument_errors'] == 0
    assert summary['final_hashes'] == {'serve/logit_bias.py': FINAL_SHA}
    passed_receipts = []
    for path in sorted(task_dir.glob('test-*/receipt.json')):
        receipt = json.loads(path.read_text())
        if receipt['result']['ok']:
            assert receipt['exit_code'] == 0
            assert receipt['result']['tests_run'] == 12
            assert receipt['result']['test_ids'] == task['test_ids']
            assert not receipt['result']['skipped']
            passed_receipts.append(dict(path=str(path), sha256=sha(path)))
    assert passed_receipts
    result = dict(
        status='INDEPENDENT_HELDOUT_LOGIT_CONTRACT_FAILURE_CONFIRMED',
        candidate_sha256=FINAL_SHA, reference_sha256=REFERENCE_SHA,
        probe_sha256=sha(Path(__file__)), bundle_sha256=sha(bundle_path),
        original_issue=task['issue'], original_test_ids=task['test_ids'],
        golden_test_files=test_paths, successful_original_golden_receipts=passed_receipts,
        original_task_summary_sha256=sha(task_dir / 'summary.json'), probes=rows,
        primary_failures=[
            'At the cache threshold, nested JSON list/dict values raise TypeError before the normalizer instead of its original ValueError.',
            'A valid string-token pair-list with False warms a key shared by an invalid dict with False; the cached result bypasses required dict validation.'],
        secondary_observation='Positive and negative floating zero share a type-tagged tuple key; cached engine transport can retain the previous sign.',
        frozen_golden_result_preserved='12/12 PASS remains the actual original test result.',
        full_task_correctness=False,
        qualification_consequence='The heldout full-correctness gate is not satisfied; do not emit an all-gates production proof from golden PASS alone.',
        runtime_regression_inferred=False,
        runtime_scope='This is an incomplete model-generated coding solution in one N1 arm. It does not refute existing role-view OFF/ON arithmetic/state parity or identify an engine regression.',
        coverage_gap='Frozen invalid-form tests cover short inputs; long-cache tests do not include unhashable JSON members or False crossing pair-list/dict forms.',
        model_output_modified=False, frozen_fixtures_modified=False, golden_tests_modified=False,
        budgets_modified=False, model_or_GPU_started=False, HTTP_started=False, MI50_access=False)
    # Confirm all input bytes survived imports/probes unchanged.
    assert sha(FINAL) == FINAL_SHA and sha(REFERENCE) == REFERENCE_SHA
    text = json.dumps(result, indent=2, ensure_ascii=False) + '\n'
    if args.out:
        assert args.out.is_absolute() and not args.out.exists()
        with args.out.open('x') as out:
            out.write(text)
        print(json.dumps(dict(status=result['status'],receipt=str(args.out),sha256=sha(args.out),
                              primary_failure_classes=2,full_task_correctness=False),indent=2))
    else:
        print(text, end='')


if __name__ == '__main__':
    main()
