"""Freeze small draft-only HEAD4 maps, without opening evaluation trajectories."""
import hashlib
import sys

import numpy as np

from swift19_shortlist import RD, TRAIN, V, vocabulary


def main():
    sys.path[:0] = [str(RD/'swift16-hidden'), str(RD.parent/'strata/serve'), str(RD.parent/'strata/tools')]
    import swift16_hidden as r
    from strata_tokenizer import UNICODE_TO_BYTE

    assert r.sha(r.__file__) == 'cc12c99682038c52e9b1c29cac22099cf220789d273edc021d0c8935a65555bb'
    data = RD/'swift16-hidden/train/pilot/hidden.bin'
    assert r.sha(data) == TRAIN
    tape = np.memmap(data, r.TRACE, 'r')
    trained = set(np.unique(tape['ids']).tolist())
    assert len(trained) == 19571 and 0 <= min(trained) and max(trained) < V
    _, vocab, types = vocabulary(r)
    code = set()
    for tok, i in vocab.items():
        if types[i] != 1:
            trained.add(i)
            continue
        raw = bytes(map(UNICODE_TO_BYTE.__getitem__, tok))
        if len(raw) == 1:
            trained.add(i)
        if raw.isascii():
            code.add(i)
    for name, pool in [('prefix', range(V)), ('ascii', sorted(code))]:
        extra = [i for i in pool if i not in trained][:49152-len(trained)]
        ids = np.array(sorted(trained.union(extra)), dtype='<i4')
        assert len(ids) == 49152 and (np.diff(ids) > 0).all()
        encoded = ids.tobytes()
        with open(name+'.bin', 'xb') as f:
            f.write(encoded)
        print(name, len(trained), len(extra), max(extra), hashlib.sha256(encoded).hexdigest())


if __name__ == '__main__':
    main()
