"""Private matched R9 endpoint discriminator. No arguments: CPU preflight only."""
import argparse
import ctypes as ct
import json
import os
from pathlib import Path
import re
import struct
import sys

import numpy as np

RD = Path('/home/radneon/strata-rd')
HERE = RD/'pp10-earlyhead'
CONFIG = RD/'pp-screen-r1/nine.json'
PINS = {CONFIG: 'aaa933e179cf392a122a1dc796799ee80c779ad980f726872a1fbfe450f8ad17',
        RD/'pp9-row/build/strata': '05c051754eb3f9127db47512c39c4ba64d6e8d6ccb65be49ed393e1f2f521ff8',
        HERE/'build/strata': '5f28730bbd0bef20391d6e5e57372063881a74ded8652137765d230451ca9f57'}


def need(ok):
    if not ok:
        raise ValueError('endpoint invariant failed')


def windows(raw, live, requests):
    """Validate complete trajectories. Exclude terminal windows from child scoring."""
    for req, r in enumerate(requests):
        y = r['tokens']
        i = 0
        counts = [0]*8
        while i < len(y)-1:
            magic, index, p, t = struct.unpack('<4q', raw.read(32))
            need(magic == 1010203040 and index == req and p == r['n']+i and 1 <= t <= 8)
            counts[t-1] += 1
            x = struct.unpack(f'<{t}i', raw.read(4*t))
            key = struct.unpack('<3q7i', live.read(52))
            need(key[:3] == (p, y[i], 8) and x == (y[i], *key[3:3+t-1]))
            margin = np.frombuffer(raw.read(4*(t-1)), '<f4')
            h = np.frombuffer(raw.read(4*4*t*8192), '<f4').reshape(4, t, 8192)
            picks = struct.unpack(f'<{t}i', raw.read(4*t))
            need(np.isfinite(h).all() and np.isfinite(margin).all() and
                 all(0 <= z < 248320 for z in (*picks, *x)))
            k = depth(x, picks)
            stop = min(i+k, len(y)-1)
            need(tuple(y[i+1:stop+1]) == picks[:stop-i])
            yield req, p, x, margin, h, picks, k, stop < len(y)-1, key[3:]
            i = stop
        need(counts == r['diagnostics']['widths']['noninitial_counts'])
    need(not raw.read(1) and not live.read(1))


def depth(x, predicted):
    return next((d for d in range(1, len(x)) if predicted[d-1] != x[d]), len(x))


def margin_depth(m):
    return int(np.argmin(m))+1 if len(m) and min(m) < 1 else len(m)+1


# Ubuntu host has reference BLAS but also oneDNN's CPU GEMM. No HIP imports.
def gemm(a, b):
    if not hasattr(gemm, 'fn'):
        f = ct.CDLL('libdnnl.so.3.6').dnnl_sgemm
        n, p, s = ct.c_int64, ct.c_void_p, ct.c_float
        f.argtypes = [ct.c_char, ct.c_char, n, n, n, s, p, n, p, n, s, p, n]
        f.restype = ct.c_int
        gemm.fn = f
    a, b = [np.ascontiguousarray(z, dtype=np.float32) for z in (a, b)]
    m, k = a.shape
    n = len(b)
    need(b.shape == (n, k))
    out = np.empty((m, n), np.float32)
    need(gemm.fn(b'N', b'T', m, n, k, 1, a.ctypes.data, k, b.ctypes.data, k,
                 0, out.ctypes.data, n) == 0)
    return out


def q8(tensor, shape):
    need(tensor.tensor_type.name == 'Q8_0' and tuple(tensor.shape) == shape[::-1])
    blocks = tensor.data.reshape(-1, 34)
    return (blocks[:, 2:].view('i1') * blocks[:, :2].view('<f2').astype('f4')).reshape(shape)


def head(path):
    import gguf
    weights = {t.name: t for t in gguf.GGUFReader(str(path)).tensors if t.name.startswith('output')}
    norm = weights['output_hc_norm.weight'].data
    need(norm.shape == (8192,) and norm.dtype == np.float32)
    return (norm, q8(weights['output_hc_down.weight'], (256, 8192)),
            q8(weights['output_hc_up.weight'], (8192, 256)), q8(weights['output.weight'], (248320, 2048)))


def sigmoid(x):
    return 1/(1+np.exp(-np.clip(x, -80, 80)))


def mix(h, norm, down, up):
    r = h.reshape(-1, 4, 2048)
    z = (r/np.sqrt((r*r).mean(axis=2, keepdims=True)+1e-6)).reshape(-1, 8192)*norm
    lo = gemm(z, down)/4
    return (z*sigmoid(gemm(lo*sigmoid(lo), up))).reshape(-1, 4, 2048).mean(axis=1)


def project(mixed, weight):
    # Approximate native q8_1 activation rounding including half-block scale.
    v = mixed.reshape(-1, 32)
    scale = np.max(np.abs(v), axis=1, keepdims=True)/127
    ratio = v/np.where(scale == 0, 1, scale)
    x = np.sign(ratio)*np.floor(np.abs(ratio)+0.5)*scale.astype('f2').astype('f4')
    return gemm(x.reshape(mixed.shape), weight)


def probe(train, final, test):
    # Small dual ridge residual lens; fixed regularization, no validation search.
    gram = gemm(train, train).astype('f8')
    gram.flat[::len(train)+1] += np.trace(gram)/len(train)
    coef = np.linalg.solve(gram, final-train)
    return test + gemm(gemm(test, train), coef.T)


def decisions(x, margin, logits):
    # Only current inputs, offers, and independent early logits are visible here.
    top = logits.argmax(axis=1)
    d = depth(x, top)
    g = margin_depth(margin)
    alternate = int(top[g-1])
    if g < len(x) and alternate == x[g]:
        scratch = logits[g-1].copy()
        scratch[alternate] = -np.inf
        alternate = int(scratch.argmax())
    return top, d, g, alternate


def evaluate(test, mixed, weight):
    start = rows = agree = eligible = correct = joint = gated = gated_joint = 0
    confident = confident_joint = 0
    rank = np.zeros(4, int)
    joint_rank = rank.copy()
    for a in range(0, len(test), 16):
        group = test[a:a+16]
        stop = start + sum(len(w[2]) for w in group)
        scores = project(mixed[start:stop], weight)
        need(np.isfinite(scores).all())
        offset = 0
        for _, _, x, m, _, picks, k, child, _ in group:
            logits = scores[offset:offset+len(x)]
            offset += len(x)
            top, d, g, alt = decisions(x, m, logits)
            rows += len(x)
            agree += int(np.sum(top == picks))
            if not child:
                continue
            eligible += 1
            label = picks[k-1]
            correct += d == k
            joint += int(d == k and top[d-1] == label)
            # A fixed one-logit top-two gap on every row consumed by the prediction.
            best = np.partition(logits[:d], -2, axis=1)[:, -2:]
            if np.min(best[:, 1]-best[:, 0]) >= 1:
                confident += 1
                confident_joint += int(d == k and top[d-1] == label)
            gated += g == k
            gated_joint += int(g == k and alt == label)
            # True-depth rank is explicitly oracle; joint rank requires predicted depth.
            v = logits[k-1]
            r = 1+np.count_nonzero(v > v[label])+np.count_nonzero(v[:label] == v[label])
            hit = r <= np.array([1, 5, 16, 64])
            rank += hit
            joint_rank += hit*(d == k)
        start = stop
    need(start == len(mixed) and eligible and joint == joint_rank[0])
    return dict(rows=rows, native_top1=agree, eligible=eligible, depth=correct, joint=joint,
                joint_fraction=joint/eligible, margin_depth=gated, margin_joint=gated_joint,
                confident=confident, confident_joint=confident_joint, coverage=confident/eligible,
                precision=confident_joint/confident if confident else None,
                oracle_depth_rank=rank.tolist(), predicted_depth_rank=joint_rank.tolist())


def baseline(test):
    # Always predict all T-1 offers accepted. B8 has no next offer for the bonus.
    eligible = attempts = correct = joint = 0
    for _, _, x, _, _, picks, k, child, offered in test:
        if child:
            eligible += 1
            correct += k == len(x)
            if len(x) < 8:
                attempts += 1
                joint += int(k == len(x) and offered[len(x)-1] == picks[k-1])
    return dict(eligible=eligible, depth=correct, attempts=attempts, joint=joint,
                coverage=attempts/eligible, precision=joint/attempts if attempts else None)


def score(arm, weights):
    requests = [json.loads(line) for line in (arm/'requests.private.jsonl').read_text().splitlines()]
    need(len(requests) == 4)
    with (arm/'early.private.bin').open('rb') as raw, (arm/'proposals.private.bin').open('rb') as live:
        data = list(windows(raw, live, requests))
    train, test = [w for w in data if w[0] < 2], [w for w in data if w[0] >= 2]
    need(train and test and max(w[1]+len(w[2]) for w in train) <= min(w[1] for w in test))
    def features(group, stage):
        return mix(np.concatenate([w[4][stage] for w in group]), *weights[:3])
    final = features(train, 3)
    sanity = evaluate(test, features(test, 3), weights[3])
    report = dict(train_rows=len(final), full_accept=baseline(test), ranks=[1, 5, 16, 64], L40=sanity,
                  sanity_ok=sanity['native_top1']/sanity['rows'] >= .95)
    if report['sanity_ok']:
        for stage in range(3):
            name = 'L'+str(10*(stage+1))
            x = features(test, stage)
            report[name] = evaluate(test, x, weights[3])
            report[name+'_ridge'] = evaluate(test, probe(features(train, stage), final, x), weights[3])
    print(json.dumps(report, indent=2))
    need(report['sanity_ok'])


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group()
    action.add_argument('--run', help='GPU capture; requires inherited exclusive gpu.lock fd 9')
    action.add_argument('--score', help='CPU-only analysis of a completed capture')
    args = parser.parse_args()
    sys.path.insert(0, str(RD/'warm-oracle'))
    import profile_native as profile
    import warm_oracle as w
    w.READERS = HERE/'source/bench/qwen4_decode'
    corpus, refs, _, _ = w.pinned_inputs()
    for path, digest in PINS.items():
        profile.pinned(path, digest, path.name)
    cfg = json.loads(CONFIG.read_bytes())
    flags, env = cfg['args'], cfg['env']
    profile.validate_cache_policy(flags, True)
    profile.clean_profile_environment(env)
    need(w.profile is profile and cfg['exe'] == '/qualified-strata' and '--vision' not in flags and
         'vision' not in cfg and env['STRATA_DFLASH2_T'] == '0' and
         not any(re.search('API_KEY|SECRET|PASSWORD|ACCESS_TOKEN|REPLAY|RECORD|FUSE_HEAD_GR', k) for k in env))
    if args.run or args.score:
        name = args.run or args.score
        need(re.fullmatch('[a-zA-Z0-9_-]+', name))
        root = HERE/name
        arm = root/'capture'
    if args.run:
        w.gpu_guard(9)
        root.mkdir(mode=0o700)
        w.ELF = RD/'pp9-row/build/strata'
        clean, _ = w.one_arm(root/'clean', 'clean', 0, flags, env, corpus)
        profile.compare(refs['00-clean'], clean, warm=True)
        w.ELF = HERE/'build/strata'
        observed, _ = w.one_arm(arm, 'census', 0, flags, dict(env,
            STRATA_PP10_ENDPOINTS='/warm-oracle-out/early.private.bin'), corpus)
        profile.compare(clean, observed, warm=True)
        profile.q.dump(root/'matched.private.json', {str(k): v for k, v in PINS.items()})
        print('Matched R9 capture complete; use --score for CPU analysis')
        return
    weights = head(flags[3])
    if args.score:
        need(json.loads((root/'matched.private.json').read_text()) == {str(k): v for k, v in PINS.items()})
        rows = [json.loads(line) for line in (arm/'requests.private.jsonl').read_text().splitlines()]
        profile.compare(refs['00-clean'], rows, warm=True)
        score(arm, weights)
    else:
        x = np.random.default_rng(42).standard_normal((2, 8192), dtype=np.float32)
        z = mix(x, *weights[:3])
        need(np.isfinite(project(z, weights[3])).all() and np.allclose(probe(z, z, z), z))
        print('Matched pins, real GGUF output HC and Q8 head, synthetic CPU projection OK')


if __name__ == '__main__':
    try:
        main()
    except Exception as exc:
        sys.exit('PP10 failed: '+type(exc).__name__+' (private detail suppressed)')
