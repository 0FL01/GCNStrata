"""Convert verifier DAG53 geometry into stripped, local shape graphs, no payloads."""
from collections import defaultdict
import sys


def load(lines):
    groups = defaultdict(list)
    for row in lines:
        fields = row.split()
        if fields[:1] != ['DAG53']:
            continue
        d,t,i,n,ty,gx,gy,gz,x,y,z,regs,lds,private,k = map(int, fields[1:16])
        seq = groups[d,t]
        deps = list(map(int, fields[16:16+k]))
        assert len(seq) == i and ty in (0,1) and len(fields) == 17+k
        assert all(0 <= j < i for j in deps)
        seq.append((n, fields[-1], (gx*gy*gz,x*y*z,lds), deps))
    for seq in groups.values():
        assert all(n == len(seq) for n,*_ in seq)
    return groups


def emit(d,t,v,seq,ranges):
    rows = []
    shared = None
    for lo,hi in ranges:
        base = len(rows)
        for i in range(lo,hi):
            _,_,shape,deps = seq[i]
            local = [base+j-lo for j in deps if j >= lo]
            if i == lo:
                if base:
                    local.append(base-1)
            else:
                assert local
                for j in deps:
                    if j < lo:
                        # Auxiliary stream FIFO across layers. Bypass omitted
                        # sibling visits by chaining the retained stream tails.
                        assert 'sigmoid_scale_rows' in seq[j][1] and 'native_quantize_q8' in seq[i][1]
                        assert shared is not None
                        local.append(shared)
            if 'sigmoid_scale_rows' in seq[i][1]:
                shared = len(rows)
            rows.append((*shape,len(local),*local))
    print(d,t,v,len(rows))
    for row in rows:
        print(*row)


if __name__ == '__main__':
    assert __debug__
    graphs = load(sys.stdin)
    for d in range(4):
        for t in (4,6,8):
            seq = graphs[d,t]
            pairs = t//2
            hc = [i for i,(_,name,_,_) in enumerate(seq) if 'gr_one_kernel' in name]
            combine = [i for i,(_,name,_,_) in enumerate(seq) if '7combineI' in name]
            hc = [i for i in hc if i < combine[-1]]  # exclude output head
            assert len(hc) == 20*pairs and len(combine) == 10*pairs
            first = []
            for i,(l,h) in enumerate(zip(hc[::2], combine)):
                assert l < hc[2*i+1] < h and (i+1 == len(combine) or h < hc[2*i+2])
                # Every pair exits via handoff_publish except GPU3's last
                # visit, where two layers per pair feed the local head.
                sent = sum('handoff_p' in row[1] for row in seq[:l])
                g = sent % pairs
                if sent == 3*pairs and d == 3:
                    g = (i-8*pairs)//2
                if not g:
                    first.append((l,h+1))
            assert len(first)==10
            emit(d,t,0,seq,[(0,len(seq))])
            emit(d,t,1,seq,first)
