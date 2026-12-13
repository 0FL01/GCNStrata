"""Lab-only R23 Dymoo observer. Run capture under both GPU locks, not on a server."""
import collections
import inspect
import json
import os
from pathlib import Path
import sys

import numpy as np

ROOT = Path.home()/'models-nvme/ttcr24-bridge'
RD = Path.home()/'strata-rd'
ELF = 'de9581dafb065171ef3e9c487de0c3d9347933b4251bcc71b9ca951580ba8022'
CFG = 'bb13576144a682bfdb4a765531cc0b3126ff62560f6b646524171c8c7444e1fd'
PILOT = RD/'swift16-hidden'
assert __debug__ and Path.cwd() == ROOT
import hashlib
assert hashlib.sha256((PILOT/'swift16_hidden.py').read_bytes()).hexdigest() == 'cc12c99682038c52e9b1c29cac22099cf220789d273edc021d0c8935a65555bb'
sys.path.insert(0, str(PILOT))
import swift16_hidden as r


def inputs(split):
    # Pinned synthetic inputs only; no pilot outputs, qualification tasks or logs.
    rows = r.inputs(split)
    counts = collections.Counter()
    for i, x in enumerate(rows):
        family = x['family']
        x.update(corpus_index=i, effective_cap=320, frozen_generated_cap=320,
                 sampled=bool(counts[family] % 2))
        counts[family] += 1
    assert set(counts.values()) == {8}
    return rows


def main():
    os.umask(0o077)
    run = sys.argv[1:]
    assert run in (['preflight'], ['capture'])
    assert r.sha(ROOT/'build/strata') == ELF
    path = RD/'pp-screen-r1/four22.json'
    assert r.sha(path) == CFG
    cfg = json.loads(path.read_bytes())
    readers = RD/'swift13-fixed/source/bench/qwen4_decode'
    assert r.sha(readers/'native_protocol.py') == 'e6006ae87922db4c15b5a82a4ddbd7c70dec622414fc55190624dcf751e7a715'
    assert r.sha(readers/'profile_native.py') == '2bf284e92e15deead1929b51f6594776f95bd392cca8ef6563751754fec10077'
    assert r.sha(RD/'warm-oracle/warm_oracle.py') == 'f3123d5354eb653c4eda182521b442bee0e0ed2b05498160a53b2e0148a4ab89'
    sys.path[:0] = [str(readers), str(RD/'warm-oracle')]
    import profile_native as profile
    import warm_oracle as w
    q = profile.q
    assert w.profile is profile and w.q is q
    profile.validate_cache_policy(cfg['args'], True)
    env = dict(cfg['env'], STRATA_DISTILL24='1')
    assert not {'STRATA_DFLASH2_RECORD','STRATA_DFLASH2_REPLAY'} & env.keys()
    assert env['STRATA_DYMOO'] == '1' and env['STRATA_DFLASH2'].endswith('attn_mix-FFNQ4.gguf')
    w.ELF = ROOT/'build/strata'
    w.MOUNTS += (ROOT.parent/'swift-qwen4-derived-r12-20261212',)
    for k in ('STRATA_DFLASH2','STRATA_SWIFT_HEAD4_IDS'):
        f = Path(env[k])
        assert f.is_file()
        if not any(f.is_relative_to(p) for p in w.MOUNTS):
            w.MOUNTS += (f,)
    assert all(p.exists() for p in w.MOUNTS)
    # Use existing native harness. Only add the private writable tape and sampling override.
    fn = inspect.getsource(w.one_arm)
    mount = '    for path in MOUNTS:'
    request = "q.native_request_line(source['ids'], cap, 1, None)"
    assert fn.count(mount) == fn.count(request) == 1
    fn = fn.replace(mount, "    cmd += ['-v',str(arm.parent/'pilot')+':/pilot:rw']\n"+mount)
    fn = fn.replace(request, 'distill_line(source, cap)')
    exec(fn, w.__dict__)

    def line(src, cap):
        text = q.native_request_line(src['ids'], cap, 1, None)
        assert 'temperature=0 top_k=1 top_p=1 ' in text
        if src['sampled']:
            text = text.replace('temperature=0 top_k=1 top_p=1 ', 'temperature=0.6 top_k=20 top_p=0.95 ')
        return text
    w.distill_line = line

    def receive(take, send, source, cap, kind, stages, begin, warm):
        diag = profile.Diagnostics()
        def observed():
            at, text = take()
            diag.observe(text)
            return at, text
        z = q.receive(observed, send, source['ids'], cap, source['case'], False, started=begin)
        assert 0 < z['generated'] <= cap and z['finish'] in ('stop', 'length', 'eos')
        assert z['output_sha256'] == q.ids_sha(z['tokens'])
        z.update(diagnostics=diag.finish(z, kind, stages), input_sha256=source['input_sha256'], sampled=source['sampled'])
        return z
    profile.receive_profile = receive
    r.disjoint(inputs('train'), inputs('heldout'))
    for split in ('train', 'heldout'):
        rows = inputs(split)
        for src in rows:
            line(src, 320)
        print(split, len(rows), sum(x['sampled'] for x in rows), ELF, flush=True)
        if run == ['preflight']:
            continue
        out = ROOT/split
        w.gpu_guard(9)
        out.mkdir(mode=0o700)
        (out/'pilot').mkdir(mode=0o700)
        res, _ = w.one_arm(out/'arm', 'clean', 0, cfg['args'], env, rows)
        log = (out/'arm/native.private.log').read_text()
        assert 'DYMOO causal=1 trained=16 prefix=8 shortlist=16' in log and 'DFlash2 HEAD4 shortlist=98304' in log
        asks = sum(v['diagnostics']['dflash']['asks'] for v in res)
        for name, size in [('asks', r.LIVE.itemsize), ('hidden', r.TRACE.itemsize), ('verdict', 24), ('bridge', 2336)]:
            assert (out/'pilot'/(name+'.bin')).stat().st_size == asks*size, name
        stats = dict(elf=ELF, config=CFG, split=split, asks=asks, requests=len(res),
                     generated=sum(v['generated'] for v in res), early=log.count('SWIFT_EARLY active=1'))
        q.dump(out/'stats.json', stats)
        print(stats, flush=True)


if __name__ == '__main__':
    main()
