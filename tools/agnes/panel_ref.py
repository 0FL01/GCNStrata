"""One independent BF16 replay of the held-out xhigh panel. No fitting."""
import argparse
import concurrent.futures
import mmap
import os
from pathlib import Path
import sys
import time
import numpy as np

root=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(root),str(Path(__file__).resolve().parent)]
import panel
import ple_probe
from serve.agnes.chat import Chat
import source


def warm(ts,layer):
    # Sequential readahead for the dense and routed tensors actually used by
    # the next CPU layer. Never touch the large PLE vocabulary here.
    start=f'model.language_model.layers.{layer}.'
    selected=[v for k,v in ts.items() if k.startswith(start) and 'ple_embedding' not in k]
    for t in sorted(selected,key=lambda x:(x['path'],x['start'])):
        view=source.array(t)
        view._mmap.madvise(getattr(mmap,"MADV_POPULATE_READ",22))  # Linux 5.14+


def reference(a,rows):
    import torch
    from oracle import Oracle,canonical,ngrams,LM
    torch.set_num_threads(12)
    torch.set_num_interop_threads(1)
    a.output.mkdir()
    ts=source.inventory(a.source)
    t0=time.monotonic()
    def progress(label):
        print(label,time.monotonic()-t0,flush=True)
        with open(os.environ['STRATA_PROGRESS'],'a') as f: print('BF16',label,file=f)
    def gathered(file):
        with np.load(file) as sparse:
            idx=sparse['indices']
            ids=sparse['ids']
            if not np.array_equal(ids,np.unique(idx)): raise ValueError('sparse IDs')
            embeds=torch.from_numpy(source.fp32(sparse['words'][np.searchsorted(ids,idx)])).flatten(1)
            return idx,embeds
    idx,embeds=gathered(a.sparse)
    upgrade=None
    if a.mixed:
        import calibration
        from mixed import Mixed
        rows=calibration.cases(Chat(a.weights))+rows
        extra,values=gathered(Path('scratch/sparse-cal.npz'))
        idx=np.concatenate([extra,idx])
        embeds=torch.cat([values,embeds])
        upgrade=Mixed(a.weights,a.mixed,ts,a.output)
    with concurrent.futures.ThreadPoolExecutor(1) as pool:
        task=pool.submit(warm,ts,0)
        cpu=Oracle(ts,a.output,rows)
        prefix=LM+'layers.1.ple.ple_embedding.'
        meta=[torch.tensor(source.array(ts[prefix+k]),dtype=torch.long) for k in
              ('layer_multipliers','ngram_heads_vocab_sizes','ngram_heads_offsets')]
        if not np.array_equal(ngrams(cpu.ids,*meta)[cpu.valid].numpy(),idx):
            raise ValueError('panel sparse lookup mismatch')
        cpu.gathered=cpu.padded(embeds)
        progress('panel loaded')
        for i in range(56):
            task.result()
            if i+1<56: task=pool.submit(warm,ts,canonical(i+1))
            k=canonical(i)
            cpu.step(i,upgrade.start(k) if upgrade else None)
            if upgrade and not 20<=i<28:
                upgrade.finish(k)
                progress('upgraded '+str(k))
            progress('layer '+str(i))
    if upgrade: upgrade.seal()
    cpu.finish()
    progress('reference complete')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=['prepare','reference'])
    p.add_argument('--source',type=Path,default=Path('/mnt/data-hdd/models/agnes-3.1-pro-bf16'))
    p.add_argument('--weights',type=Path,default=Path('/home/radneon/models/agnes-a2'))
    p.add_argument('--mixed',type=Path)
    p.add_argument('--output',type=Path,default=Path('evidence/panel'))
    p.add_argument('--sparse',type=Path,default=Path('scratch/sparse.npz'))
    a=p.parse_args()
    rows=panel.cases(Chat(a.weights))
    print(len(rows),sum(len(s['positions']) for s in rows),sum(s['length'] for s in rows),flush=True)
    if a.stage=='prepare':
        ple_probe.gather(a.source,a.sparse,rows)
        ple_probe.compare(a.weights/'ple.bin',a.sparse)
    else:
        if not os.getenv('STRATA_PROGRESS'): raise ValueError('lab job required')
        reference(a,rows)
