#!/usr/bin/env python3
"""CPU-only closure for preserved R11/047 per16 activation-extent parser failure.

The immutable GPU child logs and original failed worker receipts are inputs.
Only the old per32 image-size formula is replaced. The frozen parser still
checks every oracle count, phase, complete paired timing and declared scope.
This never upgrades model quality, capacity or runtime qualification.
"""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path


def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def load(path): return json.loads(Path(path).read_text())
def need(condition, reason):
    if not condition: raise RuntimeError(reason)
def aligned(n): return (n + 255) & ~255


def expected_counts(widths, actual):
    # Per16 A4: N2048 = 1792 bytes/row; FF512 = 448 bytes/row.
    # Three preparation edge checks, two ordinary executions per width,
    # and three extra T2 capture/A-B-A executions match the frozen probe.
    gu = down = combine = 0
    images = 3 * (aligned(8 * 448) + aligned(8 * 1792))
    for t in widths:
        repeats = 2 + (3 if not actual and t == 2 else 0)
        gu += repeats * t * 8 * 1024
        down += repeats * t * 8 * 2048
        combine += repeats * t * 2048
        images += 2 * (aligned(t * 1792) + aligned(t * 8 * 448))
        if not actual and t == 2:
            images += 3 * (aligned(8 * 1792) + aligned(64 * 448))
    return {'independent_GU_words': gu, 'independent_down_words': down,
            'independent_combine_words': combine, 'independent_A4_image_bytes': images}


def inventory(root):
    files = sorted(path for path in root.rglob('*') if path.is_file())
    need(all(not path.is_symlink() for path in files), 'Regular immutable raw evidence required')
    return {path.relative_to(root).as_posix(): sha(path) for path in files}


def run(a):
    root = Path(a.root); out = root / '047-w4a4-g16-component'
    before = inventory(root)
    need(sha(a.driver) == '9d9cb3548410c35a48d6ae7605b02dba61f86a3d14e4854fb8ecaf1816f1d985',
         'Frozen failed parser differs')
    need(sha(a.plan) == 'f0b2391fca7afd17c7ff8e8409f70f0d159d7f9b3c47956e995573e0f9c615b0',
         'Frozen component plan differs')
    need(sha(out / 'receipt.private.json') == 'ff26779669ec9fc5a4dc1a243ef8299f041266ff2c5b86e5266b5c745c71abc8',
         'Original failed component receipt differs')
    need(sha(root / 'jobs/047-w4a4-g16-component.result.json') == 'a542e6c33c49d4930b7946d2327148a5260f9458a6ee1f229f9c29cd153db8c3',
         'Original failed worker result differs')
    terminal = load(root / 'jobs/047-w4a4-g16-component.result.json')
    need(terminal['returncode'] == 1 and terminal['cleanup_error'] is None and not terminal['timed_out'] and
         terminal['job_sha256'] == '0a75b35a800667b5e5a05c0853afc0719b7df9ef06e752a077ee4430d80e781b',
         'Original worker failure or cleanup differs')
    original = load(out / 'receipt.private.json'); plan = load(a.plan)
    need(original['status'] == 'FAIL' and original['kfd_after'] == 'EMPTY' and
         original['source_commit'] == plan['source_commit'] == 'aac72694580233bd46635c5cacab76fae54114fa' and
         original['elf_sha256'] == plan['elf_sha256'] == '1d5e6237ebfcccbc24b007aab7b4acb3d9c1f0ad393dc7e9f00010464d482a3e',
         'Original source/ELF/failure scope differs')
    spec = importlib.util.spec_from_file_location('frozen_g16_component_parser', a.driver)
    parser = importlib.util.module_from_spec(spec); spec.loader.exec_module(parser)
    # Deliberately retain all scientific parser code except this one formula.
    parser.expected_counts = expected_counts
    children = []
    need(len(original['children']) == len(plan['shards']) == 4, 'Four child receipts required')
    for shard, recorded in zip(plan['shards'], original['children']):
        gpu = shard['gpu']; child = load(out / ('gpu%d.result.private.json' % gpu))
        need(child == recorded and child['physical_gpu'] == gpu and child['returncode'] == 0 and
             child['run_error'] is None and child['status'] == 'FAIL' and
             child['analysis_error'] == 'Independent oracle extent differs: independent_A4_image_bytes',
             'GPU child did not fail only the old activation extent assertion')
        decision = parser.analyze((out / ('gpu%d.private.log' % gpu)).read_text(), plan, shard)
        children.append({'physical_gpu': gpu, 'decision': decision})
    decision = parser.aggregate(children, plan)
    counters = {key: sum(c['decision']['numeric_closure'][key] for c in children)
                for key in ('independent_GU_words', 'independent_down_words', 'independent_combine_words',
                            'independent_A4_image_bytes', 'checked_bytes')}
    need(inventory(root) == before, 'Original evidence changed during CPU analysis')
    result = {'schema': 'qwen4.w4a4-g16-component-recomputed.v1',
        'status': 'CPU_RECOMPUTED_NUMERIC_PASS_ORIGINAL_WRAPPER_FAIL',
        'original_component_status': 'FAIL', 'original_worker_returncode': 1,
        'original_child_returncodes': [0, 0, 0, 0], 'original_receipts_unchanged': True,
        'corrected_parser_scope': 'Only per16 activation image extent; 1408/352 -> 1792/448 bytes per row',
        'source_commit': plan['source_commit'], 'elf_sha256': plan['elf_sha256'],
        'profile': 'qwen4-expert-affine-w4a4-g16-midpoint-v2',
        'decision': decision, 'oracle_counters': counters,
        'hardware_numeric_closures': [c['decision']['numeric_closure'] for c in children],
        'kfd_after': 'EMPTY', 'gpu_execution': False, 'model_quality_qualified': False,
        'capacity_qualified': False, 'runtime_qualified': False, 'production_qualified': False,
        'raw_files_sha256': before, 'frozen_driver_sha256': sha(a.driver),
        'plan_sha256': sha(a.plan), 'helper_sha256': sha(__file__)}
    with Path(a.out).open('x') as stream:
        json.dump(result, stream, sort_keys=True, indent=2, allow_nan=False); stream.write('\n')
    print(json.dumps({'status': result['status'], 'sha256': sha(a.out), 'out': a.out,
                      'gates': decision['gates'], 'oracle_counters': counters,
                      'comparisons': [{k: row[k] for k in ('T', 'fixture', 'complete_mean_ms', 'candidate_to_control')}
                                      for row in decision['comparisons']]}, sort_keys=True))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('root', 'plan', 'driver', 'out'): p.add_argument('--' + name, required=True)
    run(p.parse_args())
