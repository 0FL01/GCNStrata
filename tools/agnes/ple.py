"""PLE-32: 5x(32 int8 + FP16 scale) per lookup, concatenated in shard order."""
import concurrent.futures
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
from source import inventory, array, fp32, b3


def pack(words):
    x = fp32(words).reshape(-1,32)
    d = (np.max(np.abs(x), axis=1)/127).astype('<f2')
    if not np.isfinite(d).all():
        raise ValueError('PLE scale overflow')
    scale = np.maximum(d.astype('<f4'), 2**-24)[:,None]
    codes = np.rint(x/scale).clip(-127,127).astype('i1')
    z = np.empty((len(x),34),dtype='i1')
    z[:,:32] = codes
    z[:,32:] = d.view('i1').reshape(-1,2)
    err = x - codes * d.astype('<f4')[:,None]
    return z, float(np.sum(err*err)), float(np.sum(x*x))


def main(root, dest):
    ts = inventory(root)
    print('validated',len(ts),'tensors',flush=True)
    prefix='model.language_model.layers.1.ple.ple_embedding.'
    aux = [array(ts[prefix+k]) for k in ('layer_multipliers','ngram_heads_vocab_sizes','ngram_heads_offsets')]
    if [a.size for a in aux] != [3,16,16] or aux[2][-1]+aux[1][-1] > 128*2500012:
        raise ValueError('bad PLE metadata')
    path = dest/'ple.bin'
    tmp = dest/'ple.partial'
    if path.exists():
        raise FileExistsError(path)
    report = {'source':{},'seconds':0,'sse':0,'energy':0}
    t0 = time.monotonic()
    with tmp.open('xb') as f, concurrent.futures.ThreadPoolExecutor(6) as pool:
        for a in aux:
            f.write(a.tobytes())
        for i in range(128):
            t = ts[f'{prefix}ngram_embedding.shard_{i}.weight']
            if t['shape'] != [2500012,160] or t['dtype']!='BF16':
                raise ValueError('unexpected PLE shard')
            key=t['path'].name
            if key not in report['source']:
                report['source'][key]=b3(t['path'])
            words=array(t)
            for z,e,w in pool.map(pack, (words[a:a+65536] for a in range(0,len(words),65536))):
                f.write(memoryview(z))
                report['sse']+=e
                report['energy']+=w
            report['seconds']=time.monotonic()-t0
            report['relative_mse']=report['sse']/report['energy']
            print(i, f.tell(), round(report['seconds'],2), report['relative_mse'],flush=True)
        f.flush()
        os.fsync(f.fileno())
    report['blake3']=b3(tmp)
    tmp.rename(path)
    (dest/'ple.json').write_text(json.dumps(report,indent=2)+'\n')

if __name__=='__main__':
    main(*map(Path,sys.argv[1:]))
