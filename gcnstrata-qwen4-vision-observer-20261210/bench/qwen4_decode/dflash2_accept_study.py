#!/usr/bin/env python3
"""Bounded actual-tap DFlash2 study: root-owned GPU capture, then independent CPU selector analysis.

No training. All positions and precision arms are fixed before seeing outcomes.
The CPU top32/64 walks are diagnostic counterfactuals, not runtime speed claims.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import signal
import struct
import subprocess
import sys
import time
import uuid

ARTIFACTS = {
    'BF16': ('qwen4-dflash2-BF16.gguf', '4e3db7408116acb5838afa5f4db98524fcae329ce88fbf7f6dc7ea906d2945d2'),
    'Q8_0': ('qwen4-dflash2-Q8_0.gguf', 'e862dd73283c6a0bef718322319d75a4b104b457aa250b0e5a1e7c05dc5126e3'),
    'Q4_0': ('qwen4-dflash2-Q4_0.gguf', '344a5b5d53192e6f07a832617109340bc34e0056faa90342178ea839fb533fae'),
}
ARMS = (
    ('bf16_reference', 'BF16', '0', 'reference', 'native', 'BF16'),
    ('mixed_q4_q8head', 'Q4_0', '1', 'q8', 'mixed', 'BF16'),
    ('native_q8_q8head', 'Q8_0', '1', 'q8', 'native', 'Q8_0'),
    ('mixed_q4_reference_head', 'Q4_0', '1', 'reference', 'mixed', 'BF16'),
)
REFINEMENT_PREFIXES = {'mixed_q4_baseline': 0, 'mixed_q4_prefix1': 1, 'mixed_q4_prefix2': 2}
REFINEMENT_ARMS = tuple((name, 'Q4_0', '1', 'q8', 'mixed', 'BF16') for name in REFINEMENT_PREFIXES)
HEADER = struct.Struct('<8s9I2Q')


def need(ok, message):
    if not ok:
        raise RuntimeError(message)


def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def dump(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2, allow_nan=False) + '\n')


def safe_path(value):
    path = Path(value)
    need(path.is_absolute() and ':' not in str(path), 'Absolute bind-safe paths required')
    return path


def stop_owned(name, owner):
    probe = subprocess.run(['docker', 'inspect', name], capture_output=True, text=True, timeout=15)
    if probe.returncode:
        error = probe.stderr.lower()
        need('no such object' in error or 'no such container' in error,
             'Cannot inspect study cleanup state: ' + probe.stderr[-1000:])
        return {'status': 'ABSENT'}
    info = json.loads(probe.stdout)[0]
    labels = info['Config'].get('Labels') or {}
    need(info.get('Name') == '/' + name and re.fullmatch('[0-9a-f]{64}', info.get('Id', '')) and
         labels.get('qwen4.dflash2.study.owner') == owner and labels.get('qwen4.qualification.owner') == owner and
         labels.get('qwen4.prefill.frontier') == 'owned', 'Container ownership changed')
    if info.get('State', {}).get('Running'):
        subprocess.run(['docker', 'stop', '--time', '5', info['Id']], check=True, timeout=15)
    removed = subprocess.run(['docker', 'rm', info['Id']], capture_output=True, text=True, timeout=15)
    need(removed.returncode == 0 or 'no such container' in removed.stderr.lower() or 'no such object' in removed.stderr.lower(),
         'Owned study container removal failed')
    return {'status': 'REMOVED', 'container_id': info['Id']}


def inherited_locks(rows):
    need(len(rows) == 2 and {row['fd'] for row in rows} == {8, 9}, 'Both installed lock descriptors required')
    result = []
    for row in rows:
        path = Path(row['path'])
        need(path.is_absolute() and '..' not in path.parts, 'Absolute installed lock path required')
        current, installed = os.fstat(row['fd']), path.stat()
        need((current.st_dev, current.st_ino) == (installed.st_dev, installed.st_ino), 'Inherited installed lock inode differs')
        info = Path('/proc/self/fdinfo/' + str(row['fd'])).read_text()
        need(re.search(r'^lock:\s+\d+:\s+FLOCK\s+ADVISORY\s+WRITE\s+', info, re.M), 'Installed exclusive flock not held')
        result.append({'fd': row['fd'], 'path': str(path), 'device': current.st_dev, 'inode': current.st_ino})
    return result


def capture(a):
    binary, draft_dir, target, stem, out = map(safe_path, (a.binary, a.draft_dir, a.target, a.fixture, a.out))
    need(re.fullmatch(r'sha256:[0-9a-f]{64}', a.image), 'Pinned Docker image required')
    need(re.fullmatch(r'[0-9a-f]{40}', a.source), 'Full source commit required')
    need(1 <= a.anchors <= 120 and 1 <= a.reps <= 20 and 30 <= a.timeout <= 900, 'Capture bounds')
    name = os.environ.get('QWEN4_LAB_NAME', '')
    need(re.fullmatch(r'qwen4-prefill-frontier-[A-Za-z0-9_.-]+', name), 'Current admitted lease name required')
    need(sha(a.lease_plan) == a.lease_plan_sha256, 'Pinned installed lease plan differs')
    plan = json.loads(Path(a.lease_plan).read_text())
    need(plan.get('schema') == 'qwen4.decode.spec-qualification.v1', 'Installed lease plan schema')
    locks = inherited_locks(plan['locks'])
    build = json.loads(Path(a.build_receipt).read_text())
    need(build['status'] == 'COMPILE_LINK_PASS' and build['source'] == a.source, 'Build source/closure differs')
    need(sha(binary) == build['sha256']['dflash2_qwen_bench'], 'Benchmark ELF differs')
    artifacts = {}
    for key, (filename, expected) in ARTIFACTS.items():
        path = draft_dir / filename
        need(sha(path) == expected, 'Draft artifact differs: ' + key)
        artifacts[key] = {'path': str(path), 'sha256': expected}
    fixture = json.loads((stem.parent / 'fixture.private.json').read_text())
    need(fixture['status'] == 'COMPLETE_BLOCK_INPUT_TAP_FIXTURE' and fixture['width'] == 2048 and
         fixture['tap_layers'] == [20, 24, 28, 32, 36] and fixture['uncaptured_final_rows_trimmed'] == 1,
         'Actual fixture coverage differs')
    for suffix in ('.ids.bin', '.taps.f32', '.start'):
        path = Path(str(stem) + suffix)
        need(sha(path) == fixture['sha256'][path.name], 'Fixture hash differs: ' + suffix)
    out.mkdir(parents=True, exist_ok=False)
    record = {'status': 'RUNNING', 'source': a.source, 'build': build, 'artifacts': artifacts,
              'fixture': fixture, 'fixture_stem': str(stem), 'target': str(target),
              'target_stat': {'bytes': target.stat().st_size, 'mtime_ns': target.stat().st_mtime_ns},
              'driver_sha256': sha(__file__), 'anchors_requested': a.anchors, 'reps': a.reps,
              'image': a.image, 'arms': [], 'production_changed': False,
              'lease_name': name, 'lease_plan_sha256': a.lease_plan_sha256, 'inherited_locks': locks,
              'target_identity_scope': 'Existing target path and stat; full-file hash witness belongs to campaign owner',
              'sampling': 'fixed evenly spaced anchors over first <=120 available B8 positions',
              'experiment': 'own_prefix_refinement' if a.refinement else 'precision_selector_study'}
    receipt = out / 'capture.private.json'
    dump(receipt, record)
    previous_handlers = {}
    def interrupted(number, _frame):
        raise RuntimeError('Study interrupted by signal %d' % number)
    for sig in (signal.SIGTERM, signal.SIGINT):
        previous_handlers[sig] = signal.signal(sig, interrupted)
    try:
        for arm, precision, fast, head, profile, books in (REFINEMENT_ARMS if a.refinement else ARMS):
            owner = uuid.uuid4().hex
            inherited_locks(plan['locks'])
            output = out / (arm + '.study.bin')
            # Preserve host ownership/private mode even when the container runs as root.
            output.touch(mode=0o600, exist_ok=False)
            cmd = ['docker', 'run', '--rm', '--name', name, '--pull', 'never', '--network', 'none',
                   '--device=/dev/kfd', '--device=/dev/dri', '--group-add=video', '--ipc=host',
                   '--ulimit', 'memlock=-1:-1', '--label', 'qwen4.dflash2.study.owner=' + owner,
                   '--label', 'qwen4.prefill.frontier=owned', '--label', 'qwen4.qualification.owner=' + owner,
                   '-v', str(binary) + ':/dflash-benchmark:ro']
            for path in sorted({draft_dir, target.parent, stem.parent}):
                cmd += ['-v', str(path) + ':' + str(path) + ':ro']
            cmd += ['-v', str(out) + ':' + str(out) + ':rw']
            env = {'ROCR_VISIBLE_DEVICES': '0', 'STRATA_DFLASH2_QWEN_FAST': fast,
                   'STRATA_DFLASH2_QWEN_HEAD': head, 'STRATA_DFLASH2_QWEN_PROFILE': profile}
            for key, value in env.items():
                cmd += ['-e', key + '=' + value]
            cmd += ['--entrypoint', '/dflash-benchmark', a.image, artifacts[precision]['path'], str(target),
                    'refine' if a.refinement else 'inspect', str(stem), str(output), str(a.anchors), str(a.reps)]
            if a.refinement:
                cmd += [str(REFINEMENT_PREFIXES[arm])]
            item = {'name': arm, 'precision': precision, 'books': books, 'env': env, 'command': cmd,
                    'output': str(output), 'owner': owner, 'status': 'RUNNING'}
            if a.refinement:
                item['own_frozen_prefix'] = REFINEMENT_PREFIXES[arm]
            record['arms'].append(item)
            dump(receipt, record)
            begin = time.monotonic()
            native_log = out / (arm + '.log')
            try:
                # Persist native diagnostics before cleanup, including timeouts/signals.
                with native_log.open('wb') as log:
                    proc = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, timeout=a.timeout)
                item.update(returncode=proc.returncode, elapsed_seconds=time.monotonic() - begin)
            finally:
                # SIGTERM/INT cleanup is bounded; outer lease cleanup recognizes this exact name.
                for sig in previous_handlers:
                    signal.signal(sig, signal.SIG_IGN)
                try:
                    item['cleanup'] = stop_owned(name, owner)
                finally:
                    for sig in previous_handlers:
                        signal.signal(sig, interrupted)
            need(proc.returncode == 0 and '\nPASS STUDY ' in native_log.read_text(), 'Native study failed: ' + arm)
            need(60 < output.stat().st_size <= 16 * 1024 * 1024, 'Study output bound')
            item.update(status='PASS_NATIVE_CAPTURE', sha256=sha(output), bytes=output.stat().st_size)
            dump(receipt, record)
        record['status'] = 'PASS_NATIVE_CAPTURE'
    except Exception as exc:
        record.update(status='FAIL', error=str(exc))
        raise
    finally:
        for sig, handler in previous_handlers.items():
            signal.signal(sig, handler)
        dump(receipt, record)
    print(json.dumps({'status': record['status'], 'receipt': str(receipt), 'arms': len(record['arms'])}))


def load_numpy():
    global np, GGUF
    for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
        os.environ[key] = '2'
    import numpy as np
    here = Path(__file__).resolve()
    tools = next((p for p in (here.parent / 'tools', here.parents[2] / 'tools')
                  if (p / 'dflash2_qwen_reference.py').is_file()), None)
    need(tools is not None, 'Stage tools/dflash2_qwen_reference.py and tools/gguf_reader.py')
    sys.path.insert(0, str(tools))
    from dflash2_qwen_reference import GGUF


def read_study(path):
    raw = Path(path).read_bytes()
    need(HEADER.size <= len(raw) <= 16 * 1024 * 1024, 'Study binary bound')
    magic, version, count, width, hidden, rank, top, reps, warmups, vocab, first, rows = HEADER.unpack_from(raw)
    need(magic in (b'DF2STDY1', b'DF2RFIN1') and (version, width, hidden, rank, top, warmups, vocab) ==
         (1, 8, 2048, 256, 64, 2, 248320), 'Study protocol/geometry differs')
    need(1 <= count <= 120 and 1 <= reps <= 20 and 0 <= first <= rows - width <= 1000000, 'Study dimensions')
    at, records = HEADER.size, []
    frozen = 0
    if magic == b'DF2RFIN1':
        need(at + 4 <= len(raw), 'Truncated refinement header')
        frozen = struct.unpack_from('<I', raw, at)[0]
        at += 4
        need(0 <= frozen <= 2, 'Refinement frozen prefix bound')
    steps = width - 1
    last = min(rows - width, first + 119)

    def array(dtype, shape):
        nonlocal at
        size = math.prod(shape) * np.dtype(dtype).itemsize
        need(at + size <= len(raw), 'Truncated study record')
        a = np.frombuffer(raw, dtype=dtype, count=math.prod(shape), offset=at).reshape(shape).copy()
        at += size
        return a

    for index in range(count):
        pos = int(array('<u8', (1,))[0])
        expected = first if count == 1 else first + index * (last - first) // (count - 1)
        need(pos == expected, 'Study position differs from precommitted sampling')
        truth = array('<i4', (width,))
        tokens = array('<i4', (steps,))
        first_tokens = array('<i4', (steps,)) if magic == b'DF2RFIN1' else tokens.copy()
        original_ids, original_unary = array('<i4', (steps, 16)), array('<f4', (steps, 16))
        gold_rank = array('<i4', (steps,))
        top_ids, unary = array('<i4', (steps, top)), array('<f4', (steps, top))
        hidden_values = array('<f4', (width, hidden))
        projected = array('<f4', (steps, rank))
        timing = array('<f8', (reps, 5))
        for ids in (truth, tokens, first_tokens, original_ids, top_ids):
            need(np.all((ids >= 0) & (ids < vocab)), 'Out of vocabulary ID')
        need(all(np.isfinite(x).all() for x in (unary, hidden_values, projected, timing)), 'Nonfinite observation')
        need(np.all(timing >= 0) and np.all((gold_rank >= 1) & (gold_rank <= vocab)), 'Invalid timing/rank')
        need(np.array_equal(original_ids, top_ids[:, :16]) and
             float(np.max(np.abs(original_unary - unary[:, :16]))) <= 1e-4, 'Diagnostic top16 differs')
        for s in range(steps):
            need(len(set(top_ids[s].tolist())) == top and
                 np.array_equal(np.lexsort((top_ids[s], -unary[s])), np.arange(top)), 'Invalid top64 order')
            found = np.flatnonzero(top_ids[s] == truth[s + 1])
            need(bool(len(found)) == bool(gold_rank[s] <= top) and
                 (not len(found) or found[0] + 1 == gold_rank[s]), 'Gold rank/top64 differs')
            if s >= frozen:
                need(tokens[s] in original_ids[s], 'Unfrozen proposal absent from top16')
        need(np.array_equal(tokens[:frozen], first_tokens[:frozen]), 'Own frozen proposals changed')
        if not frozen:
            need(np.array_equal(tokens, first_tokens), 'Baseline first-pass identity differs')
        records.append(dict(position=pos, truth=truth, tokens=tokens, gold_rank=gold_rank, top_ids=top_ids,
                            unary=unary, hidden=hidden_values, projected=projected, timing=timing,
                            first_tokens=first_tokens))
    need(at == len(raw), 'Trailing study bytes')
    return {'count': count, 'reps': reps, 'first': first, 'rows': rows, 'records': records,
            'frozen': frozen, 'refinement': magic == b'DF2RFIN1'}


def selector_scores(projected, predecessor, successors, unary):
    """Independent serial FP32 FMA: same rank order, no GPU kernel reuse."""
    ps = np.multiply(predecessor, projected, dtype=np.float32)
    acc = np.zeros(len(successors), dtype=np.float32)
    for c in range(256):
        # The exact product of two float32 numbers fits float64. Round once per FMA.
        acc = (acc.astype(np.float64) + np.float64(ps[c]) * successors[:, c].astype(np.float64)).astype(np.float32)
    return np.add(acc, unary, dtype=np.float32)


def prefix(tokens, truth):
    wrong = np.flatnonzero(tokens != truth[1:])
    return int(wrong[0]) if len(wrong) else len(tokens)


def histogram(values, bins=8):
    return np.bincount(np.asarray(values, dtype=np.int32), minlength=bins).tolist()


def relative(a, b):
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    return np.sqrt(np.sum((a - b) ** 2, axis=-1) / np.maximum(np.sum(b ** 2, axis=-1), 1e-30))


def distribution(values):
    values = np.asarray(values, dtype=np.float64)
    return {'mean': float(values.mean()), 'median': float(np.median(values)),
            'p95': float(np.quantile(values, .95)), 'max': float(values.max())}


def analyze_arm(study, books_path):
    records = study['records']
    frozen = study.get('frozen', 0)
    all_ids = np.unique(np.concatenate([np.concatenate((r['truth'], r['first_tokens'], r['top_ids'].reshape(-1))) for r in records]))
    source = GGUF(books_path)
    need(source.shape('selector_predecessor.weight') == (248320, 256) and
         source.shape('selector_successor.weight') == (248320, 256), 'Selector codebook geometry')
    pred = source.f32('selector_predecessor.weight', all_ids)
    succ = source.f32('selector_successor.weight', all_ids)
    need(np.isfinite(pred).all() and np.isfinite(succ).all(), 'Nonfinite codebooks')

    def scores(r, s, previous, count):
        return selector_scores(r['projected'][s], pred[np.searchsorted(all_ids, previous)],
                               succ[np.searchsorted(all_ids, r['top_ids'][s, :count])], r['unary'][s, :count])

    counts = {str(k): {'teacher_correct': np.zeros(7, dtype=np.int64),
                       'walk_correct': np.zeros(7, dtype=np.int64), 'prefixes': []} for k in (16, 32, 64)}
    first_failures = {'complete_7': 0, 'selector_with_gold_in_top16': 0,
                      'cutoff_rank17_32': 0, 'cutoff_rank33_64': 0, 'cutoff_rank65_plus': 0}
    if frozen:
        first_failures['frozen_first_pass_mismatch'] = 0
    rank_rows, native_correct, raw_top1, exposure, cases = [], np.zeros(7, dtype=np.int64), np.zeros(7, dtype=np.int64), 0, []
    for r in records:
        gold, ids = r['truth'][1:], r['top_ids']
        rank_rows.append(r['gold_rank'])
        native_correct += r['tokens'] == gold
        raw_top1 += ids[:, 0] == gold
        native_prefix = prefix(r['tokens'], r['truth'])
        if native_prefix == 7:
            first_failures['complete_7'] += 1
        elif native_prefix < frozen:
            first_failures['frozen_first_pass_mismatch'] += 1
        else:
            rank = int(r['gold_rank'][native_prefix])
            key = ('selector_with_gold_in_top16' if rank <= 16 else 'cutoff_rank17_32' if rank <= 32
                   else 'cutoff_rank33_64' if rank <= 64 else 'cutoff_rank65_plus')
            first_failures[key] += 1
        case = {'position': r['position'], 'native_prefix': native_prefix, 'gold_rank': r['gold_rank'].tolist(), 'counterfactual': {}}
        for k in (16, 32, 64):
            teacher, walk = r['first_tokens'][:frozen].tolist(), r['first_tokens'][:frozen].tolist()
            previous = int(r['first_tokens'][frozen - 1]) if frozen else int(r['truth'][0])
            for s in range(frozen, 7):
                ts = scores(r, s, int(r['truth'][s]), k)
                teacher.append(int(ids[s, int(np.argmax(ts))]))
                ws = ts if previous == int(r['truth'][s]) else scores(r, s, previous, k)
                token = int(ids[s, int(np.argmax(ws))])
                walk.append(token)
                previous = token
            teacher, walk = np.asarray(teacher), np.asarray(walk)
            if k == 16:
                need(np.array_equal(walk, r['tokens']), 'Independent selector differs from native walk at position %d' % r['position'])
                need(prefix(teacher, r['truth']) == native_prefix, 'Teacher-forced prefix invariant')
                exposure += int(np.sum(teacher != walk))
            item = counts[str(k)]
            item['teacher_correct'] += teacher == gold
            item['walk_correct'] += walk == gold
            item['prefixes'].append(prefix(walk, r['truth']))
            case['counterfactual'][str(k)] = {'teacher_tokens': teacher.tolist(), 'walk_tokens': walk.tolist(),
                                            'prefix': prefix(walk, r['truth'])}
        cases.append(case)
    ranks = np.stack(rank_rows)
    summary = {'anchors': study['count'], 'proposal_positions': 7 * study['count'], 'own_frozen_prefix': frozen,
               'native_correct_by_depth': native_correct.tolist(), 'raw_head_top1_correct_by_depth': raw_top1.tolist(),
               'recall_by_depth': {str(k): np.sum(ranks <= k, axis=0).tolist() for k in (1, 16, 32, 64)},
               'first_rejection_cause': first_failures, 'positions_affected_by_wrong_predecessor': exposure,
               'independent_selector_exact_tokens': 7 * study['count'], 'selector_candidates': {}}
    for key, item in counts.items():
        summary['selector_candidates'][key] = {'teacher_correct_by_depth': item['teacher_correct'].tolist(),
            'walk_correct_by_depth': item['walk_correct'].tolist(), 'prefix_histogram': histogram(item['prefixes']),
            'mean_accepted_prefix': float(np.mean(item['prefixes'])), 'mean_output_proxy': 1 + float(np.mean(item['prefixes']))}
    timing = np.concatenate([r['timing'] for r in records])
    summary['ordinary_ask_ms'] = {name: distribution(timing[:, i]) for i, name in enumerate(('wall', 'gpu', 'layers', 'head', 'selector'))}
    summary['timing_samples'] = len(timing)
    return summary, cases


def analyze(a):
    load_numpy()
    receipt = json.loads(Path(a.capture).read_text())
    need(receipt['status'] == 'PASS_NATIVE_CAPTURE', 'Capture is incomplete')
    need([x['name'] for x in receipt['arms']] == [x[0] for x in ARMS], 'Precision arm inventory differs')
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=False)
    result = {'status': 'RUNNING', 'capture_sha256': sha(a.capture), 'driver_sha256': sha(__file__), 'arms': {},
              'scope': 'One actual AgentOps row18 trajectory; overlapping teacher-forced windows; no E2E TG claim',
              'timing_scope': 'Warmed ordinary native ask only; context encoding, export and diagnostic passes excluded',
              'wide_scope': 'Top32/64 CPU selector counterfactual on actual native hidden/head; no latency qualification',
              'teacher_forcing': 'Actual target context taps and anchor; selector additionally receives true previous token for diagnosis',
              'head_q8': 'All 248320 vocabulary logits, then global top16; Q8 names weight format, not candidate count'}
    dump(out / 'analysis.private.json', result)
    begin, studies = time.monotonic(), {}
    try:
        for item in receipt['arms']:
            need(sha(item['output']) == item['sha256'], 'Study capture changed')
            artifact = receipt['artifacts'][item['books']]
            need(sha(artifact['path']) == artifact['sha256'], 'Selector codebook artifact changed')
            study = read_study(item['output'])
            studies[item['name']] = study
            summary, cases = analyze_arm(study, artifact['path'])
            result['arms'][item['name']] = summary
            dump(out / (item['name'] + '.cases.private.json'), cases)
            dump(out / 'analysis.private.json', result)
            print(json.dumps({'arm': item['name'], 'status': 'PASS_CPU_SELECTOR', 'elapsed_seconds': time.monotonic() - begin}), flush=True)
        reference = studies['bf16_reference']['records']
        result['precision_comparison'] = {}
        for name, study in studies.items():
            if name == 'bf16_reference':
                continue
            hidden_errors, projection_errors, overlap, wins, losses = [], [], [], 0, 0
            need(len(reference) == len(study['records']), 'Arm anchor count differs')
            for base, candidate in zip(reference, study['records']):
                need(base['position'] == candidate['position'] and np.array_equal(base['truth'], candidate['truth']), 'Arm trajectory differs')
                hidden_errors.extend(relative(candidate['hidden'][1:], base['hidden'][1:]))
                projection_errors.extend(relative(candidate['projected'], base['projected']))
                overlap.extend(len(set(x[:16]) & set(y[:16])) for x, y in zip(base['top_ids'], candidate['top_ids']))
                b, c = prefix(base['tokens'], base['truth']), prefix(candidate['tokens'], candidate['truth'])
                wins += c > b
                losses += c < b
            result['precision_comparison'][name] = {'hidden_relative_l2': distribution(hidden_errors),
                'selector_projection_relative_l2': distribution(projection_errors), 'top16_overlap': distribution(overlap),
                'prefix_longer_than_bf16': wins, 'prefix_shorter_than_bf16': losses}
        quantized = studies['mixed_q4_q8head']['records']
        head_ref = studies['mixed_q4_reference_head']['records']
        need(all(np.array_equal(x['hidden'], y['hidden']) and np.array_equal(x['projected'], y['projected'])
                 for x, y in zip(quantized, head_ref)), 'Head-only control changed draft hidden or selector projection')
        result['head_only_control'] = {'hidden_and_projection_bitwise_identical': True,
            'q8_activation_prefix_longer': sum(prefix(x['tokens'], x['truth']) > prefix(y['tokens'], y['truth']) for x, y in zip(quantized, head_ref)),
            'q8_activation_prefix_shorter': sum(prefix(x['tokens'], x['truth']) < prefix(y['tokens'], y['truth']) for x, y in zip(quantized, head_ref))}
        result['status'] = 'PASS_ACTUAL_TAP_ACCEPTANCE_DIAGNOSTICS'
    except Exception as exc:
        result.update(status='FAIL', error=str(exc))
        raise
    finally:
        result['elapsed_seconds'] = time.monotonic() - begin
        dump(out / 'analysis.private.json', result)
    print(json.dumps({'status': result['status'], 'receipt': str(out / 'analysis.private.json')}))


def analyze_refinement(a):
    load_numpy()
    receipt = json.loads(Path(a.capture).read_text())
    need(receipt['status'] == 'PASS_NATIVE_CAPTURE' and receipt.get('experiment') == 'own_prefix_refinement',
         'Completed own-prefix capture required')
    need([x['name'] for x in receipt['arms']] == list(REFINEMENT_PREFIXES), 'Fixed refinement inventory differs')
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=False)
    result = {'status': 'RUNNING', 'capture_sha256': sha(a.capture), 'driver_sha256': sha(__file__), 'arms': {},
              'scope': 'One actual trajectory, fixed overlapping anchors; no E2E throughput claim',
              'conditioning': 'First ordinary ask proposes all tokens; second pass embeds and freezes its first 1/2 proposals',
              'timing_scope': 'Warmed complete one/two-pass ask including host readback and embedding staging; excludes context and diagnostics',
              'gold_access': 'Only benchmark scoring/inspection sees continuation IDs; ask_refined accepts anchor and prefix count only',
              'untrained_mechanism': 'Additional real embeddings in the query block are an untrained intervention, not a supported checkpoint feature'}
    begin, studies = time.monotonic(), {}
    try:
        for item in receipt['arms']:
            need(sha(item['output']) == item['sha256'], 'Refinement capture changed')
            books = receipt['artifacts'][item['books']]
            need(sha(books['path']) == books['sha256'], 'Selector artifact changed')
            study = read_study(item['output'])
            need(study['refinement'] and study['frozen'] == item['own_frozen_prefix'] == REFINEMENT_PREFIXES[item['name']],
                 'Refinement prefix/format differs')
            studies[item['name']] = study
            summary, cases = analyze_arm(study, books['path'])
            summary['complete_ask_ms'] = summary.pop('ordinary_ask_ms')
            result['arms'][item['name']] = summary
            dump(out / (item['name'] + '.cases.private.json'), cases)
        base = studies['mixed_q4_baseline']['records']
        if a.baseline_capture:
            previous = json.loads(Path(a.baseline_capture).read_text())
            need(previous['status'] == 'PASS_NATIVE_CAPTURE', 'Previous baseline capture incomplete')
            old = next(x for x in previous['arms'] if x['name'] == 'mixed_q4_q8head')
            need(sha(old['output']) == old['sha256'], 'Previous baseline output changed')
            old_records = read_study(old['output'])['records']
            need(len(old_records) == len(base), 'Previous baseline anchor count differs')
            for before, now in zip(old_records, base):
                need(before['position'] == now['position'] and all(np.array_equal(before[key], now[key]) for key in
                     ('truth', 'tokens', 'gold_rank', 'top_ids', 'unary', 'hidden', 'projected')),
                     'Fresh baseline differs from the original ordinary ask')
            result['previous_baseline'] = {'capture_sha256': sha(a.baseline_capture),
                                           'every_observation_except_timing_bitwise_identical': True}
        base_summary = result['arms']['mixed_q4_baseline']
        base_mean = base_summary['selector_candidates']['16']['mean_accepted_prefix']
        base_wall = base_summary['complete_ask_ms']['wall']['mean']
        result['paired_effect'] = {}
        for name in ('mixed_q4_prefix1', 'mixed_q4_prefix2'):
            frozen = REFINEMENT_PREFIXES[name]
            records = studies[name]['records']
            need(len(records) == len(base), 'Refinement anchor count differs')
            transitions = np.zeros((8, 8), dtype=np.int64)
            for before, after in zip(base, records):
                need(before['position'] == after['position'] and np.array_equal(before['truth'], after['truth']) and
                     np.array_equal(before['tokens'], after['first_tokens']), 'Refinement first pass differs from baseline')
                b, c = prefix(before['tokens'], before['truth']), prefix(after['tokens'], after['truth'])
                need((b >= frozen and c >= frozen) or (b < frozen and b == c), 'Frozen-prefix acceptance invariant')
                transitions[b, c] += 1
            summary = result['arms'][name]
            delta = summary['selector_candidates']['16']['mean_accepted_prefix'] - base_mean
            extra_ms = summary['complete_ask_ms']['wall']['mean'] - base_wall
            # y1/(L+dt) > y0/L requires L > y0*dt/(y1-y0). L is the whole baseline round.
            required_round = (1 + base_mean) * extra_ms / delta if delta > 0 else None
            result['paired_effect'][name] = {'prefix_transition_counts': transitions.tolist(),
                'longer': int(np.triu(transitions, 1).sum()), 'shorter': int(np.tril(transitions, -1).sum()),
                'mean_additional_accepted': delta, 'mean_extra_ask_wall_ms': extra_ms,
                'break_even_baseline_whole_round_ms': required_round,
                'break_even_scope': 'Equal verifier and other work assumed; adaptive verifier width/trajectory can invalidate this proxy'}
        result['status'] = 'PASS_OWN_PREFIX_REFINEMENT_DIAGNOSTICS'
    except Exception as exc:
        result.update(status='FAIL', error=str(exc))
        raise
    finally:
        result['elapsed_seconds'] = time.monotonic() - begin
        dump(out / 'refinement.private.json', result)
    print(json.dumps({'status': result['status'], 'receipt': str(out / 'refinement.private.json'),
                      'paired_effect': result.get('paired_effect', {})}))


def ablate(a):
    """Fixed unary-only control. No parameter search or additional model evaluation."""
    load_numpy()
    receipt = json.loads(Path(a.capture).read_text())
    previous = json.loads(Path(a.analysis).read_text())
    need(receipt['status'] == 'PASS_NATIVE_CAPTURE' and
         previous['status'] == 'PASS_ACTUAL_TAP_ACCEPTANCE_DIAGNOSTICS' and
         previous['capture_sha256'] == sha(a.capture), 'Completed original study required')
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=False)
    result = {'status': 'RUNNING', 'capture_sha256': sha(a.capture), 'analysis_sha256': sha(a.analysis),
              'driver_sha256': sha(__file__), 'arms': {},
              'scope': 'Fixed CPU head-top1 control on retained actual native logits; no alpha fit or training',
              'timing_scope': 'No new GPU timing; original selector GPU duration is an upper bound on removable work'}
    try:
        for item in receipt['arms']:
            need(sha(item['output']) == item['sha256'], 'Study capture changed')
            records = read_study(item['output'])['records']
            cases_path = Path(a.analysis).parent / (item['name'] + '.cases.private.json')
            cases = json.loads(cases_path.read_text())
            need(len(records) == len(cases), 'Case inventory differs')
            native, unary, differences, wide_changes = [], [], [], {'32': 0, '64': 0}
            for r, case in zip(records, cases):
                n, u = prefix(r['tokens'], r['truth']), prefix(r['top_ids'][:, 0], r['truth'])
                need(case['position'] == r['position'] and case['native_prefix'] == n and
                     case['counterfactual']['16']['walk_tokens'] == r['tokens'].tolist(), 'Case/native identity differs')
                for k in wide_changes:
                    wide_changes[k] += case['counterfactual'][k]['prefix'] != n
                native.append(n)
                unary.append(u)
                differences.append({'position': r['position'], 'native_prefix': n, 'unary_prefix': u})
            result['arms'][item['name']] = {
                'anchors': len(records), 'native_prefix_histogram': histogram(native),
                'head_top1_prefix_histogram': histogram(unary),
                'native_mean_accepted_prefix': float(np.mean(native)),
                'head_top1_mean_accepted_prefix': float(np.mean(unary)),
                'head_top1_longer': sum(u > n for n, u in zip(native, unary)),
                'head_top1_shorter': sum(u < n for n, u in zip(native, unary)),
                'net_accepted_tokens': sum(unary) - sum(native),
                'wide_candidate_changed_prefixes': wide_changes,
                'original_selector_gpu_ms': previous['arms'][item['name']]['ordinary_ask_ms']['selector'],
                'cases_sha256': sha(cases_path)}
            dump(out / (item['name'] + '.unary.private.json'), differences)
        result['status'] = 'PASS_FIXED_HEAD_TOP1_CONTROL'
    except Exception as exc:
        result.update(status='FAIL', error=str(exc))
        raise
    finally:
        dump(out / 'ablation.private.json', result)
    print(json.dumps(result))


def main():
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='action', required=True)
    c = sub.add_parser('capture')
    for name in ('binary', 'build-receipt', 'source', 'draft-dir', 'target', 'fixture', 'out', 'image', 'lease-plan', 'lease-plan-sha256'):
        c.add_argument('--' + name, required=True)
    c.add_argument('--anchors', type=int, default=64)
    c.add_argument('--reps', type=int, default=3)
    c.add_argument('--timeout', type=int, default=360)
    c.add_argument('--refinement', action='store_true')
    c.set_defaults(function=capture)
    x = sub.add_parser('analyze')
    x.add_argument('--capture', required=True)
    x.add_argument('--out', required=True)
    x.set_defaults(function=analyze)
    u = sub.add_parser('ablate')
    for name in ('capture', 'analysis', 'out'):
        u.add_argument('--' + name, required=True)
    u.set_defaults(function=ablate)
    r = sub.add_parser('analyze-refinement')
    for name in ('capture', 'out'):
        r.add_argument('--' + name, required=True)
    r.add_argument('--baseline-capture')
    r.set_defaults(function=analyze_refinement)
    a = p.parse_args()
    a.function(a)


if __name__ == '__main__':
    main()
