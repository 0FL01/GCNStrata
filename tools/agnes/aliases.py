"""Prove equality of the three passes byte for byte, including dense weights."""
from pathlib import Path
import json
import sys
import time
from source import inventory, array, b3


def prove(ts):
    start = time.monotonic()
    layers = []
    for i in range(20,32):
        prefix = f'model.language_model.layers.{i}.'
        layers.append({k.removeprefix(prefix):t for k,t in ts.items() if k.startswith(prefix)})
    report = {'source':{},'aliases':{},'bytes_compared':0}
    for i,base in enumerate(layers[:4]):
        if len(base)!=24:
            raise ValueError(f'bad layer {20+i}')
        # Whole-tensor copies avoid alternating 4 KiB seeks between HDD files.
        original = {k:array(t).copy() for k,t in base.items()}
        for j in (i+4,i+8):
            other=layers[j]
            if set(other)!=set(base):
                raise ValueError(f'key mismatch: {j+20}')
            for path in sorted({t['path'] for t in other.values()}):
                report['source'][path.name]=b3(path)
            for k,t in other.items():
                a,b=original[k],array(t)
                if (a.shape!=b.shape or a.dtype!=b.dtype or
                    any(not (a.ravel()[p:p+2**24]==b.ravel()[p:p+2**24]).all() for p in range(0,a.size,2**24))):
                    raise ValueError(f'different bytes: {j+20} {k}')
                report['bytes_compared']+=a.nbytes
            report['aliases'][str(j+20)]=i+20
            print(j+20,i+20,len(base),report['bytes_compared'],round(time.monotonic()-start,1),flush=True)
        del original
    report['seconds']=time.monotonic()-start
    return report

if __name__=='__main__':
    result=prove(inventory(Path(sys.argv[1])))
    Path(sys.argv[2]).write_text(json.dumps(result,indent=2)+'\n')
