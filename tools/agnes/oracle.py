"""Independent Agnes text control: original checkpoint words, CPU FP32 arithmetic.

Call step(0)...step(55), fitting ONLY x[:o.ncal], down[:10*o.ncal]. Rows are
sequence-major without padding, then descending router rank (down only).
After step, o.routes[token, rank] identifies down[10*token + rank].
Cases are synthetic chat bodies without the common system/tool boilerplate.
Replay each heldout sequence from empty state; position p means logits AFTER
feeding ids[p]. Write the selected rows in descriptor order as raw LE float32.
Compare with `python oracle.py OUTDIR native.f32` (nats, teacher forcing).
"""
import json
import math
import mmap
from pathlib import Path
import sys

import numpy as np
import torch
import torch.nn.functional as F

if __package__:
    from . import source
else:
    import source

LM = 'model.language_model.'
EOS = 248044
V = 248320


def cases():
    rows = json.loads(Path(__file__).with_name('oracle_cases.json').read_text())
    for row in rows:
        row['length'] = n = len(row['ids'])
        if not 2 <= n <= 2048 or not all(0 <= t < V for t in row['ids']):
            raise ValueError('invalid case or outside dense QSA budget')
        row['positions'] = (np.linspace(0, n-2, min(48, n-1), dtype=int).tolist()
                            if row['split'] == 'heldout' else [])
    splits = [r['split'] for r in rows]
    if sorted(set(splits)) != ['calibration', 'heldout'] or splits != sorted(splits):
        raise ValueError('expected calibration then heldout sequences')
    return rows


def canonical(i):
    return 20 + i % 4 if 24 <= i < 32 else i


def mapped(t):
    # Private mapping allows a zero-copy torch view. Never mutate the view.
    dtype = {'BF16': torch.bfloat16, 'F32': torch.float32}[t['dtype']]
    raw = np.memmap(t['path'], mode='c', offset=t['start'], dtype='u1', shape=t['size'])
    return torch.from_numpy(raw).view(dtype).reshape(t['shape'])


def rms(x):
    return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-6)


def grouped(x, weight):
    return rms(x.unflatten(-1, (4, 2560))).flatten(-2) * (1 + weight)


def hyper(h, w, final=False):
    z = grouped(h, w('hc_norm.weight'))
    low = F.silu(F.linear(z, w('input_mix_weight_down.weight')) / 4)
    mix = F.linear(low, w('input_mix_weight_up.weight')).sigmoid()
    x = (z * mix).unflatten(-1, (4, 2560)).mean(-2)
    if final:
        return x
    inject = 2 * (F.linear(z, w('block_inject_weight.weight')) / 4).sigmoid()
    return x, inject


def inject(h, y, scale):
    return h + (y[:, None, :] * scale[:, :, None]).flatten(1)


def conv(x, kernel, dilation=1):
    # Depthwise cross-correlation with left zero padding, then SiLU.
    x = F.pad(x.transpose(1, 2), (dilation * (kernel.shape[-1]-1), 0))
    return F.silu(F.conv1d(x, kernel, groups=x.shape[1], dilation=dilation)).transpose(1, 2)


def ngrams(ids, mult, sizes, offsets):
    prev = F.pad(ids, (1, 0), value=EOS)[:, :-1]
    older = F.pad(prev, (1, 0), value=EOS)[:, :-1]
    # EOS itself still sees its left context. Only subsequent lookbacks stop.
    older = torch.where(prev == EOS, EOS, older)
    two = (ids * mult[0]) ^ (prev * mult[1])
    three = two ^ (older * mult[2])
    return torch.cat((two[..., None] % sizes[:8], three[..., None] % sizes[8:]), -1) + offsets


def ple_lookup(ts, ids):
    base = LM + 'layers.1.ple.ple_embedding.'
    meta = [torch.tensor(source.array(ts[base+k]), dtype=torch.long) for k in
            ('layer_multipliers', 'ngram_heads_vocab_sizes', 'ngram_heads_offsets')]
    indices = ngrams(ids, *meta).flatten().numpy()
    shards, local = np.divmod(indices, 2500012)
    words = np.empty((len(indices), 160), dtype='<u2')
    for shard in np.unique(shards):
        t = ts[f'{base}ngram_embedding.shard_{shard}.weight']
        if t['dtype'] != 'BF16' or t['shape'] != [2500012, 160]:
            raise ValueError('invalid PLE shard')
        mask = shards == shard
        src = source.array(t)
        src._mmap.madvise(mmap.MADV_RANDOM)
        unique, inverse = np.unique(local[mask], return_inverse=True)
        words[mask] = src[unique][inverse]
    return torch.from_numpy(source.fp32(words)).reshape(*ids.shape, 2560)


def ple(h, emb, w):
    k = grouped(F.linear(emb, w('key_proj.weight')), w('norm_key.weight'))
    q = grouped(h, w('norm_query.weight'))
    gate = (k*q).unflatten(-1, (4, 2560)).sum(-1, keepdim=True) / math.sqrt(2560)
    gate = (gate.abs().clamp_min(1e-6).sqrt() * gate.sign()).sigmoid()
    v = (gate * F.linear(emb, w('value_proj.weight')).unsqueeze(-2)).flatten(-2)
    return v + conv(grouped(v, w('norm_conv.weight')), w('conv1d.weight'), 3)


def rotary(x):
    # Transformers v5.19.0 _compute_yarn_parameters: floor/ceil correction
    # bounds 14,22 (original 262144, beta 32/1). Text T,H,W coincide.
    j = torch.arange(32, dtype=torch.float32)
    period = 1e7 ** (j / 32)
    ext = 1 - ((j-14) / 8).clamp(0, 1)
    inv = (1/(4*period)) * (1-ext) + (1/period) * ext
    phase = torch.arange(x.shape[-2])[:, None] * inv
    scale = 1 + .1 * math.log(4)
    c, s = phase.cos() * scale, phase.sin() * scale
    a, b = x[..., :32], x[..., 32:64]
    return torch.cat((a*c - b*s, b*c + a*s, x[..., 64:]), -1)


def global_attn(x, w):
    q, gate = F.linear(x, w('q_proj.weight')).unflatten(-1, (24, 512)).chunk(2, -1)
    k = F.linear(x, w('k_proj.weight')).unflatten(-1, (2, 256))
    v = F.linear(x, w('v_proj.weight')).unflatten(-1, (2, 256))
    q = rotary((rms(q) * (1+w('q_norm.weight'))).transpose(1, 2))
    k = rotary((rms(k) * (1+w('k_norm.weight'))).transpose(1, 2))
    scores = (q @ k.repeat_interleave(12, 1).transpose(-1, -2)) / 16
    future = torch.ones(scores.shape[-2:], dtype=torch.bool).triu(1)
    probs = scores.masked_fill_(future, -torch.inf).softmax(-1)
    y = probs @ v.transpose(1, 2).repeat_interleave(12, 1)
    return F.linear((y.transpose(1, 2) * gate.sigmoid()).flatten(-2), w('o_proj.weight'))


def recurrent(q, k, v, decay, beta):
    # Decode recurrence, not a chunked approximation. Batch over heads.
    b, t, heads, dim = v.shape
    state = v.new_zeros(b*heads, q.shape[-1], dim)
    out = torch.empty_like(v)
    for i in range(t):
        state.mul_(decay[:, i].reshape(-1, 1, 1))
        key = k[:, i].reshape(b*heads, 1, -1)
        mem = torch.bmm(key, state).reshape(b, heads, dim)
        delta = (v[:, i] - mem) * beta[:, i, :, None]
        state.addcmul_(key.transpose(1, 2), delta.reshape(-1, 1, dim))
        out[:, i] = torch.bmm(q[:, i].reshape(b*heads, 1, -1), state).reshape(b, heads, dim)
    return out


def linear_attn(x, w):
    def proj(name):
        return F.linear(x, w(f'in_proj_{name}.weight'))

    def unit(y):
        y = y.unflatten(-1, (16, 128))
        return (y * torch.rsqrt(y.square().sum(-1, keepdim=True)+1e-6)).repeat_interleave(3, 2)

    q, k, v = conv(proj('qkv'), w('conv1d.weight')).split((2048, 2048, 6144), -1)
    decay = (-w('A_log').exp() * F.softplus(proj('a') + w('dt_bias'))).exp()
    y = recurrent(unit(q)/math.sqrt(128), unit(k), v.unflatten(-1, (48, 128)),
                  decay, proj('b').sigmoid())
    gated = (rms(y) * w('norm.weight')).flatten(-2) * proj('z').sigmoid()
    return F.linear(gated, w('out_proj.weight'))


def experts(x, gate_up, down, ids, probs, observe=None, ncal=0):
    # Stream one expert at a time, accumulate by ascending expert id.
    y = torch.zeros_like(x)
    inputs = x.new_empty(ids.numel(), down.shape[-1])
    order = ids.flatten().argsort(stable=True)
    counts = ids.flatten().bincount(minlength=len(down))
    for e, slots in enumerate(order.split(counts.tolist())):
        if not slots.numel():
            continue
        tokens = slots // ids.shape[1]
        gate, up = F.linear(x[tokens], gate_up[e].float()).chunk(2, -1)
        a = F.silu(gate) * up
        inputs[slots] = a
        matrix=down[e].float()
        projected=F.linear(a,matrix)
        route=probs.flatten()[slots,None]
        if observe is not None:
            # Slots are sorted stably; pass calibration data only. Do not rank
            # on control-team trajectories, even in a joint CPU traversal.
            n=int((tokens<ncal).sum())
            if n:
                observe(e,x[tokens[:n]],a[:n],matrix,projected[:n],route[:n])
        y[tokens] += projected*route
    return y, inputs


def moe(x, w, observe=None, ncal=0):
    shared = F.silu(F.linear(x, w('shared_expert.gate_proj.weight')))
    shared *= F.linear(x, w('shared_expert.up_proj.weight'))
    shared = F.linear(shared, w('shared_expert.down_proj.weight'))
    shared *= F.linear(x, w('shared_expert_gate.weight')).sigmoid()
    probs, ids = F.linear(x, w('gate.weight')).softmax(-1).topk(10)
    probs /= probs.sum(-1, keepdim=True)
    y, inputs = experts(x, w('experts.gate_up_proj', False), w('experts.down_proj', False), ids, probs,observe,ncal)
    return y + shared, inputs, ids


class Oracle:
    def __init__(self, ts, outdir, sequences=None, gathered=None):
        self.ts, self.outdir = ts, outdir
        self.sequences = cases() if sequences is None else sequences
        self.gathered = gathered
        self.ncal = sum(s['length'] for s in self.sequences if s['split'] == 'calibration')
        lengths = torch.tensor([s['length'] for s in self.sequences])
        self.valid = torch.arange(int(lengths.max())) < lengths[:, None]
        self.ids = torch.nn.utils.rnn.pad_sequence([torch.tensor(s['ids']) for s in self.sequences],
                                                  batch_first=True, padding_value=EOS)
        self.h = mapped(ts[LM+'embed_tokens.weight'])[self.ids[self.valid]].float().repeat(1, 4)
        self.routes = None
        self.checks = []
        self.probes = [self.ncal, int(lengths.sum())-2]

    def weights(self, prefix):
        def read(name, expand=True):
            a = mapped(self.ts[LM + prefix + name])
            return a.float() if expand else a
        return read

    def padded(self, x):
        y = x.new_zeros(*self.valid.shape, x.shape[-1])
        y[self.valid] = x
        return y

    @torch.inference_mode()
    def step(self, i, observe=None):
        if i != len(self.checks) or i >= 56:
            raise ValueError('expected sequential logical layers 0..55')
        prefix = f'layers.{canonical(i)}.'
        h = self.h
        # All sequence operations are causal. Right padding cannot contribute
        # to real tokens and is discarded before routing or any calibration.
        if i == 1:
            embeddings = self.gathered if self.gathered is not None else ple_lookup(self.ts, self.ids)
            h = h + ple(self.padded(h), embeddings, self.weights(prefix+'ple.'))[self.valid]
        a, scale = hyper(h, self.weights(prefix+'attn_hyper_connection.'))
        if i % 4 == 3:
            y = global_attn(self.padded(a), self.weights(prefix+'self_attn.'))
        else:
            y = linear_attn(self.padded(a), self.weights(prefix+'linear_attn.'))
        h = inject(h, y[self.valid], scale)
        x, scale = hyper(h, self.weights(prefix+'mlp_hyper_connection.'))
        m, down, ids = moe(x, self.weights(prefix+'mlp.'),observe,self.ncal)
        h = inject(h, m, scale)
        if not torch.isfinite(h).all():
            raise ValueError(f'nonfinite residual at layer {i}')
        check = {'logical': i, 'canonical': canonical(i), 'experts': ids[self.probes].tolist()}
        for name, val in [('attention_input', a), ('attention_output', y[self.valid]),
                          ('mlp_input', x), ('mlp_output', m), ('residual', h)]:
            samples = val[self.probes]
            check[name] = dict(rms=samples.square().mean(-1).sqrt().tolist(),
                               first8=samples[:, :8].tolist())
        self.checks.append(check)
        self.h = h
        self.routes = ids.numpy()
        return x.numpy(), down.numpy()

    @torch.inference_mode()
    def finish(self):
        if len(self.checks) != 56:
            raise ValueError('incomplete oracle')
        positions = torch.zeros_like(self.valid)
        for b, row in enumerate(self.sequences):
            positions[b, row['positions']] = True
        x = hyper(self.h[positions[self.valid]], self.weights('hyper_connection_mixer.'), final=True)
        head = mapped(self.ts['lm_head.weight'])
        logits = torch.cat([F.linear(x, block.float()) for block in head.split(16384)], -1)
        if logits.shape != (len(x), V) or not torch.isfinite(logits).all():
            raise ValueError('invalid logits')
        logits.numpy().astype('<f4', copy=False).tofile(self.outdir/'oracle.f32')
        desc = dict(sequences=self.sequences, ncal=self.ncal, probe_rows=self.probes,
                    checks=self.checks, shape=list(logits.shape), dtype='<f4',
                    layout='sequence then zero-based position; logits after feeding ids[position]',
                    arithmetic='torch CPU FP32 from source checkpoint', torch_version=torch.__version__)
        (self.outdir/'oracle.json').write_text(json.dumps(desc, indent=2, allow_nan=False)+'\n')


def compare(outdir, native):
    desc = json.loads((outdir/'oracle.json').read_text())
    targets = [s['ids'][p+1] for s in desc['sequences'] for p in s['positions']]
    arrays = [np.memmap(path, dtype='<f4', mode='r').reshape(desc['shape'])
              for path in (outdir/'oracle.f32', native)]
    if len(targets) != len(arrays[0]) or not targets:
        raise ValueError('invalid positions')
    metrics = []
    for t, ref, test in zip(targets, *arrays):
        if not np.isfinite(ref).all() or not np.isfinite(test).all():
            raise ValueError('nonfinite logits')
        lp, lq = [torch.tensor(row, dtype=torch.float64).log_softmax(0) for row in (ref, test)]
        metrics.append([float((lp.exp()*(lp-lq)).sum()), ref.argmax() == test.argmax(),
                        float(-lp[t]), float(-lq[t])])
    kl, agreement, ref_nll, nll = np.mean(metrics, axis=0).tolist()
    return dict(rows=len(targets), kl_ref_native=kl, top1_agreement=agreement,
                ref_nll=ref_nll, native_nll=nll, delta_nll=nll-ref_nll)


if __name__ == '__main__':
    torch.set_num_threads(1)
    print(json.dumps(compare(*map(Path, sys.argv[1:])), indent=2))
