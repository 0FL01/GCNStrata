#!/usr/bin/env python3
"""CPU discovery of one-DOT8 A4 activation choices on retained real MoE frames.

Original Q4_K GU and Q5_K down weights are unchanged. This compares FP32 CPU
matrix products, not native GPU reductions or task quality. A8-to-A4 preparation
is explicit so a future implementation can share an arithmetic target across
prefill, scalar decode and speculative verification. No tensor-error threshold
admits or rejects a model precision profile here.
"""
import argparse
import ctypes
import hashlib
import json
import os
from pathlib import Path
import struct
import subprocess
import time

# The experiment is small, and must not consume unbounded BLAS worker pools.
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'
import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def need(condition, message):
    if not condition:
        raise RuntimeError(message)

def frame(path, digest):
    need(sha(path) == digest, 'Capture hash differs')
    data = Path(path).read_bytes()
    need(data[:8] == b'Q4MOCAP1', 'Capture format differs')
    h = struct.unpack_from('<17q', data, 8)
    t, n, k = h[5:8]
    need(h[0] == 1 and 1 <= t <= 8 and n == 2048 and k == 8 and
         h[13] == 256 and h[14] == 512 and h[12] == 65536, 'Unsupported actual resident frame')
    at = 144
    result = {'header': list(h), 'T': t, 'N': n, 'K': k, 'layer': h[4]}
    for name, count, dtype, shape in [('x', t*n, '<f4', (t, n)), ('ids', t*k, '<i4', (t, k)),
                                    ('weights', t*k, '<f4', (t, k)), ('shared', t*n, '<f4', (t, n)),
                                    ('shared_gate', t, '<f4', (t,)), ('output', t*n, '<f4', (t, n)),
                                    ('tokens', t, '<i4', (t,))]:
        result[name] = np.frombuffer(data, dtype=dtype, count=count, offset=at).copy().reshape(shape)
        at += count*4
    need(at == len(data), 'Capture extent differs')
    need(all(np.isfinite(result[x]).all() for x in ('x', 'weights', 'shared', 'shared_gate', 'output')), 'Nonfinite capture')
    need(all(len(set(row.tolist())) == 8 and np.all((row >= 0) & (row < 256)) for row in result['ids']), 'Invalid routes')
    return result

def bank(path, digest, layer):
    need(sha(path) == digest, 'Expert bank hash differs')
    raw = Path(path).read_bytes()
    need(raw[:8] == b'Q4W8PK01', 'Expert bank format differs')
    h = struct.unpack_from('<8Q', raw, 8)
    need(h[:6] == (1, layer, 12, 13, 2048, 512) and 8 <= layer <= 31 and
         1 <= h[6] <= 64 and h[7] == 1900544, 'Only original Q4_K GU/Q5_K down admitted')
    ids = np.frombuffer(raw, '<i4', count=h[6], offset=72).copy()
    need(ids.tolist() == sorted(set(ids.tolist())) and np.all((ids >= 0) & (ids < 256)), 'Expert ID inventory differs')
    offset = 72+4*h[6]
    need(len(raw) == offset+h[6]*h[7], 'Expert bank extent differs')
    return ids, np.frombuffer(raw, np.uint8, offset=offset).reshape(h[6], h[7])

def a8(values):
    shape = values.shape
    groups = values.reshape(-1, 32).astype(np.float32)
    scale = np.max(np.abs(groups), axis=1, keepdims=True)/np.float32(127)
    codes = np.rint(np.divide(groups, scale, out=np.zeros_like(groups), where=scale != 0))
    codes = np.clip(codes, -127, 127).astype(np.float32)
    rounded = scale.astype(np.float16).astype(np.float32)
    reconstructed = (codes*rounded).reshape(shape)
    need(np.isfinite(reconstructed).all(), 'A8 proxy overflow')
    return reconstructed, codes, rounded

def a4_choices(x8, codes, d8):
    variants = {}
    for group in (32, 16, 8):
        x = x8.reshape(-1, group)
        d = np.max(np.abs(x), axis=1, keepdims=True)/np.float32(7)
        q = np.clip(np.rint(np.divide(x, d, out=np.zeros_like(x), where=d != 0)), -7, 7)
        variants['symmetric_a4_g'+str(group)] = (q*d).reshape(x8.shape)
    q = np.clip(np.rint(codes/np.float32(16)), -8, 7)
    variants['a8_round16_clamp'] = (q*(np.float32(16)*d8)).reshape(x8.shape)
    q = np.floor(codes/np.float32(16))
    variants['a8_high4_midpoint'] = (d8*(np.float32(16)*q+np.float32(8))).reshape(x8.shape)
    low = np.min(codes, axis=1, keepdims=True)
    high = np.max(codes, axis=1, keepdims=True)
    step = (high-low)/np.float32(15)
    q = np.rint(np.divide(codes-low, step, out=np.zeros_like(codes), where=step != 0))-np.float32(8)
    variants['a8_minmax_a4_g32'] = (d8*(step*q+low+np.float32(8)*step)).reshape(x8.shape)
    need(all(np.isfinite(x).all() for x in variants.values()), 'Nonfinite A4 reconstruction')
    return variants

def error(reference, candidate):
    a = np.asarray(reference, np.float64).ravel()
    b = np.asarray(candidate, np.float64).ravel()
    need(a.shape == b.shape and np.isfinite(a).all() and np.isfinite(b).all(), 'Invalid proxy output')
    delta = b-a
    norm = float(np.dot(a, a))
    other = float(np.dot(b, b))
    return {'words': int(a.size), 'nrmse': float(np.sqrt(np.dot(delta, delta)/norm)) if norm else 0.0,
            'max_absolute': float(np.max(np.abs(delta))),
            'cosine': float(np.dot(a, b)/np.sqrt(norm*other)) if norm and other else None}

def run(args):
    start = time.monotonic()
    f = frame(args.capture, args.capture_sha256)
    ids, blobs = bank(args.bank, args.bank_sha256, f['layer'])
    need(set(f['ids'].ravel()) <= set(ids), 'A routed expert is absent')
    work = Path(args.build_dir); work.mkdir(parents=True, exist_ok=True)
    library = work/'activation_precision_proxy.so'
    command = [args.cxx, '-std=c++20', '-O2', '-shared', '-fPIC', '-ffp-contract=off',
               '-I', str(REPO/'include'), str(HERE/'activation_precision_proxy.cpp'), '-o', str(library)]
    compiled = subprocess.run(command, capture_output=True, text=True, timeout=60)
    need(compiled.returncode == 0, 'CPU reference build failed: '+compiled.stderr[-3000:])
    dll = ctypes.CDLL(str(library)); dequant = dll.strata_activation_proxy_dequant
    dequant.argtypes = [ctypes.c_int, np.ctypeslib.ndpointer(np.uint8, flags='C_CONTIGUOUS'), ctypes.c_size_t,
                       np.ctypeslib.ndpointer(np.float32, flags='C_CONTIGUOUS'), ctypes.c_size_t]
    dequant.restype = ctypes.c_int
    x8, codes, scales = a8(f['x'])
    inputs = {'reference_a8': x8, **a4_choices(x8, codes, scales)}
    outputs = {key: np.empty((f['T'], 8, 2048), np.float32) for key in inputs}
    gu_values = {key: np.empty((f['T'], 8, 1024), np.float32) for key in inputs}
    hidden_values = {key: np.empty((f['T'], 8, 512), np.float32) for key in inputs}
    for slot, expert in enumerate(ids):
        gu = np.empty((1024, 2048), np.float32)
        down = np.empty((2048, 512), np.float32)
        need(dequant(12, blobs[slot, :1179648], 1179648, gu, gu.size) == 0, 'GU dequantization failed')
        need(dequant(13, blobs[slot, 1179648:], 720896, down, down.size) == 0, 'Down dequantization failed')
        need(np.isfinite(gu).all() and np.isfinite(down).all(), 'Nonfinite original weight')
        for token, route in np.argwhere(f['ids'] == expert):
            for name, activations in inputs.items():
                z = gu @ activations[token]
                gate, up = z[:512], z[512:]
                with np.errstate(over='ignore'):
                    hidden = (gate/(np.float32(1)+np.exp(-gate)))*up
                h8, _, _ = a8(hidden)
                gu_values[name][token, route] = z
                hidden_values[name][token, route] = h8
                outputs[name][token, route] = down @ h8
    combined = {}
    for name in inputs:
        # Captured shared output is already gated. Keep it unchanged in every arm.
        y = f['shared'].copy()
        for route in range(8):
            y = y + outputs[name][:, route]*f['weights'][:, route, None]
        combined[name] = y
    results = {}
    for name in inputs:
        if name == 'reference_a8': continue
        results[name] = {'activation': error(x8, inputs[name]),
                         'gu': error(gu_values['reference_a8'], gu_values[name]),
                         'hidden_a8': error(hidden_values['reference_a8'], hidden_values[name]),
                         'expert_down': error(outputs['reference_a8'], outputs[name]),
                         'routed_plus_shared': error(combined['reference_a8'], combined[name]),
                         'per_route_down': [{'token': t, 'route': j, 'expert': int(f['ids'][t, j]),
                                             **error(outputs['reference_a8'][t, j], outputs[name][t, j])}
                                            for t in range(f['T']) for j in range(8)]}
    source_files = {str(path.relative_to(REPO)): sha(path) for path in
                    (Path(__file__), HERE/'activation_precision_proxy.cpp', REPO/'include/strata/artifact/dequant.hpp')}
    result = {'schema': 'qwen4.activation-precision.cpu-discriminator.v1', 'status': 'CPU_PROXY_MEASURED',
              'source_commit': subprocess.check_output(['git', '-C', str(REPO), 'rev-parse', 'HEAD'], text=True).strip(),
              'source_files': source_files, 'numpy_version': np.__version__, 'build_command': command,
              'cpu_helper_sha256': sha(library), 'capture_sha256': args.capture_sha256, 'bank_sha256': args.bank_sha256,
              'layer': f['layer'], 'actual_T': f['T'], 'actual_route_rows': f['T']*8,
              'distinct_experts': len(ids), 'original_raw_weight_bytes': int(blobs.size),
              'original_GU_down_types': [12, 13], 'reference_activation': error(f['x'], x8),
              'reference_combined_vs_captured_native': error(f['output'], combined['reference_a8']),
              'variants': results, 'seconds': time.monotonic()-start,
              'limits': ['One retained actual narrow frame, not calibration coverage of the model.',
                         'CPU decoded-weight FP32 matmul and approximate Q8_1 reconstruction; no native reduction/rounding parity.',
                         'Original GU/down weights and route/shared inputs unchanged. Only GU activation precision varies.',
                         'Native A4 arithmetic, speed, task quality, state and capacity remain unmeasured.',
                         'A4 g16/g8 and minmax require additional scale/offset work; half the DOT8 count does not imply twice the operator speed.'],
              'gpu_executed': False, 'old_tensor_error_threshold': None, 'model_quality_qualified': False,
              'model_performance_qualified': False, 'promotion_qualified': False}
    with Path(args.output).open('x') as out:
        json.dump(result, out, indent=2, allow_nan=False); out.write('\n')
    print(json.dumps({'status': result['status'], 'output_sha256': sha(args.output),
                      'reference_vs_capture': result['reference_combined_vs_captured_native'],
                      'variants': {k: {n: v[n]['nrmse'] for n in ('activation', 'gu', 'hidden_a8', 'expert_down', 'routed_plus_shared')} for k, v in results.items()},
                      'seconds': result['seconds']}, indent=2))

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('capture', 'capture-sha256', 'bank', 'bank-sha256', 'build-dir', 'output'):
        parser.add_argument('--'+name, required=True)
    parser.add_argument('--cxx', default='c++')
    run(parser.parse_args())
