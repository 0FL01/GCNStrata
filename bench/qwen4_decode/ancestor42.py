"""Draw27 all-anchor development traces -> numeric tree geometry only."""
import heapq
import sys
from pathlib import Path
import numpy as np

D = Path(sys.argv[1])
seed = int(sys.argv[2])
dt = np.dtype([('pos','i8'),('anchor','i8'),('steps','i8'),('ids','i4',(7,16)),('edges','f4',(7,16,16))])
z = np.fromfile(D/'edges.bin', dt)
assert len(z) and np.all(z['steps']==7)
c = (z['pos'][:,None,None]+np.arange(7)[None,:,None]).astype('u8')
h = np.uint64(seed) ^ (c*np.uint64(0x9E3779B97F4A7C15)) ^ (z['ids'].astype('u8')*np.uint64(0xD1B54A32D192ED03))
h += np.uint64(0x9E3779B97F4A7C15)
h = (h^(h>>30))*np.uint64(0xBF58476D1CE4E5B9)
h = (h^(h>>27))*np.uint64(0x94D049BB133111EB)
h ^= h>>31
g = -np.log(-np.log(np.minimum(np.nextafter(1.,0.),((h>>11).astype(float)+.5)/2**53)))
w = (z['edges']+.70*g[:,:,None,:])/1.5
w -= np.logaddexp.reduce(w, axis=3, keepdims=True)
for window in w:
    queue = [(0., (), -1)]
    parents = []
    for i in range(8):
        cost, path, parent = heapq.heappop(queue)
        parents.append(parent)
        if len(path)==7:
            break
        row = window[len(path), path[-1] if path else 0]
        for b in np.argsort(-row)[:7]:
            heapq.heappush(queue, (cost-row[b], path+(int(b),), i))
    print(*parents)
