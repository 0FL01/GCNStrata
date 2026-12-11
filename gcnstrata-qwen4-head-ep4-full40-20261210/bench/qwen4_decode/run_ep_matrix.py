#!/usr/bin/env python3
"""Run actual-layer EP probes under a caller-owned GPU lease.

No service control. The supplied profile receipt and inherited native dispatch
environment bind the experiment. A passing microbenchmark is not TG evidence.
"""
import argparse
import collections
import hashlib
import json
import os
from pathlib import Path
import statistics
import subprocess
import time

from capture import read_capture, route_report


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for data in iter(lambda: f.read(1 << 20), b''):
            h.update(data)
    return h.hexdigest()


def ints(text, allowed):
    values = [int(x) for x in text.split(',')]
    if not values or len(set(values)) != len(values) or any(x not in allowed for x in values):
        raise ValueError(f'invalid distinct list: {text}')
    return values


def run(args):
    widths = ints(args.widths, (1, 2, 4, 8))
    ranks = ints(args.ranks, (2, 4))
    layers = ints(args.layers, range(40)) if args.layers else None
    if not 1 <= args.iterations <= 10000 or not 1 <= args.samples_per_shape <= 256 or args.timeout < 1:
        raise ValueError('invalid bounded iteration/sample/timeout control')
    args.binary = args.binary.resolve(strict=True)
    args.profile_receipt = args.profile_receipt.resolve(strict=True)
    shards = [x.resolve(strict=True) for x in args.gguf]
    if any(',' in str(x) for x in shards):
        raise ValueError('the native probe uses comma-separated GGUF paths')
    buckets = collections.defaultdict(list)
    for path in sorted(args.capture_dir.rglob('moe-*.bin')):
        c = read_capture(path)
        m = c['meta']
        if m['T'] in widths and (layers is None or m['layer'] in layers):
            if m['device'] != m['layer'] // 10:
                raise ValueError('the requested matrix expects the qualified PP4 ownership')
            if m['groups'] != 1:
                raise ValueError('split-group fixtures need a distinct reference scheduling experiment')
            buckets[(m['layer'], m['T'])].append(c)
    if layers is None:
        layers = sorted({key[0] for key in buckets})
    missing = [(l, t) for l in layers for t in widths if len(buckets[l, t]) < args.samples_per_shape]
    if not layers or missing:
        raise ValueError(f'missing actual captures/samples for {missing or widths}')
    chosen = []
    for key in sorted(buckets):
        frames = sorted(buckets[key], key=lambda c: (c['meta']['window'], c['meta']['pos'], c['path']))
        chosen.extend(frames[:args.samples_per_shape])
    args.out.mkdir(parents=True, exist_ok=False)
    envelope = {
        'scope': 'Actual-layer MICRO, no complete verifier or model TG claim',
        'binary': str(args.binary), 'elf_sha256': sha(args.binary),
        'profile_receipt': str(args.profile_receipt), 'profile_receipt_sha256': sha(args.profile_receipt),
        'shards': [{'path': str(p), 'bytes': p.stat().st_size, 'mtime_ns': p.stat().st_mtime_ns} for p in shards],
        'weight_identity': 'Bound by caller profile receipt; this driver does not hash multi-GiB shards during a hardware lease.',
        'environment': {k: v for k, v in os.environ.items() if k.startswith(('STRATA_', 'HIP_', 'HSA_', 'ROCR_', 'GPU_'))},
        'selection': 'First requested number of bounded actual frames by window/position for every layer/T; no route-based selection.',
        'routing': route_report(chosen), 'results': [],
    }
    result_path = args.out / 'matrix.private.json'
    result_path.write_text(json.dumps(envelope, indent=2, sort_keys=True) + '\n')
    for c in chosen:
        m = c['meta']
        for n in ranks:
            owner = m['device']
            devices = [owner, owner ^ 1] if n == 2 else [owner] + [d for d in range(4) if d != owner]
            stem = f"l{m['layer']}-t{m['T']}-w{m['window']}-v{m['instance']}-p{m['pid']}-ep{n}"
            command = [str(args.binary), ','.join(map(str, shards)), str(Path(c['path']).resolve()),
                       ','.join(map(str, devices)), str(args.iterations)]
            start = time.monotonic()
            with (args.out / (stem + '.jsonl')).open('wb') as stdout, (args.out / (stem + '.stderr')).open('wb') as stderr:
                try:
                    code = subprocess.run(command, stdout=stdout, stderr=stderr, timeout=args.timeout).returncode
                except subprocess.TimeoutExpired:
                    code = 'TIMEOUT'
            row = {'argv': command, 'capture_sha256': c['sha256'], 'returncode': code,
                   'wall_s': time.monotonic() - start, 'layer': m['layer'], 'T': m['T'], 'ranks': n,
                   'status': 'FAIL', 'timing': []}
            records = []
            try:
                records = [json.loads(x) for x in (args.out / (stem + '.jsonl')).read_text().splitlines() if x.strip()]
            except json.JSONDecodeError as e:
                row['parse_error'] = str(e)
            if code == 0 and records and records[-1].get('kind') == 'closure' and records[-1].get('status') == 'PASS':
                row['status'] = 'PASS'
                for placement in ('striped', 'contiguous'):
                    timing = [r for r in records if r.get('kind') == 'timing' and r.get('placement') == placement]
                    ref = [r for r in timing if r['arm'] == 'reference']
                    ep = [r for r in timing if r['arm'] == 'EP']
                    if len(ref) != 4 or len(ep) != 4:
                        row['status'] = 'FAIL'
                        continue
                    a = statistics.median(r['gpu_median_us'] for r in ref)
                    b = statistics.median(r['gpu_median_us'] for r in ep)
                    row['timing'].append({'placement': placement, 'reference_gpu_us': a, 'EP_gpu_us': b,
                                          'component_ratio': a / b,
                                          'reference_wall_us': statistics.median(r['wall_median_us'] for r in ref),
                                          'EP_wall_us': statistics.median(r['wall_median_us'] for r in ep)})
            envelope['results'].append(row)
            result_path.write_text(json.dumps(envelope, indent=2, sort_keys=True) + '\n')
            print(json.dumps(row), flush=True)
            if row['status'] != 'PASS':
                return 1
    return 0


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--binary', required=True, type=Path)
    p.add_argument('--gguf', required=True, action='append', type=Path)
    p.add_argument('--profile-receipt', required=True, type=Path)
    p.add_argument('--capture-dir', required=True, type=Path)
    p.add_argument('--out', required=True, type=Path)
    p.add_argument('--widths', default='1,2,4,8')
    p.add_argument('--layers', default='')
    p.add_argument('--ranks', default='2,4')
    p.add_argument('--samples-per-shape', type=int, default=1)
    p.add_argument('--iterations', type=int, default=30)
    p.add_argument('--timeout', type=int, default=120)
    args = p.parse_args()
    try:
        return run(args)
    except (OSError, ValueError) as e:
        p.error(str(e))


if __name__ == '__main__':
    raise SystemExit(main())
