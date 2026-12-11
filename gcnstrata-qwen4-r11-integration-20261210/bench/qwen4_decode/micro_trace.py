#!/usr/bin/env python3
"""Read the bounded Q4TRACE protocol. Calibration and coverage fail closed.

Clock model: one affine, constant-frequency device wall clock over the bracketed
capture. Every pre/post round trip constrains both rate and offset. The nominal
HIP rate is only an admission interval (+/-5000 ppm), never the point estimate.
Only interiors valid for EVERY feasible clock mapping enter overlap evidence.
"""
import argparse
from collections import defaultdict
from fractions import Fraction as F
import hashlib
import json
import math
from pathlib import Path


def require(test, message):
    if not test:
        raise ValueError(message)


def clip(poly, a, b, limit):
    """Exact rational polygon clipping in (ns/tick, host offset) coordinates."""
    result = []
    for p, q in zip(poly, poly[1:] + poly[:1]):
        vp, vq = a*p[0] + b*p[1] - limit, a*q[0] + b*q[1] - limit
        if vp <= 0:
            result.append(p)
        if (vp < 0 < vq) or (vq < 0 < vp):
            t = vp / (vp - vq)
            result.append((p[0] + t*(q[0]-p[0]), p[1] + t*(q[1]-p[1])))
    return list(dict.fromkeys(result))


class Clock:
    def __init__(self, brackets, nominal_khz, resolution_ns):
        require(nominal_khz > 0 and resolution_ns > 0, 'clock metadata')
        require(len(brackets) == 64, 'need 32 pre and 32 post brackets')
        brackets = sorted(brackets, key=lambda x: (x['side'], x['ordinal']))
        require([(b['side'], b['ordinal']) for b in brackets] ==
                [(s, i) for s in (0, 1) for i in range(1, 33)], 'calibration ordinals')
        require(all(0 <= b['before'] <= b['after'] and b['after']-b['before'] <= 200000000
                    for b in brackets), 'invalid round trip')
        require(all(b['tick'] < c['tick'] and b['after'] < c['before']
                    for b, c in zip(brackets, brackets[1:])), 'nonmonotonic calibration')
        self.tick0 = brackets[0]['tick']
        self.host0 = brackets[0]['before']
        self.lo_tick, self.hi_tick = self.tick0, brackets[-1]['tick']
        nominal = F(1000000, nominal_khz)
        self.margin = 2*nominal + resolution_ns
        a0, a1 = nominal*F(995, 1000), nominal*F(1005, 1000)
        b0, b1 = -self.margin, brackets[0]['after']-self.host0+self.margin
        poly = [(a0,b0),(a1,b0),(a1,b1),(a0,b1)]
        for b in brackets:
            x = b['tick']-self.tick0
            poly = clip(poly, F(x), F(1), F(b['after']-self.host0)+self.margin)
            poly = clip(poly, F(-x), F(-1), F(self.host0-b['before'])+self.margin)
            require(poly, 'clock rate/offset inconsistent with round-trip evidence')
        self.poly = poly
        self.rate = min(p[0] for p in poly), max(p[0] for p in poly)
        self.report = {
            'model': 'affine constant-frequency wall clock, interpolation only',
            'nominal_khz': nominal_khz, 'ns_per_tick_bounds': list(map(float, self.rate)),
            'nominal_deviation_ppm_bounds': [float((v/nominal-1)*1000000) for v in self.rate],
            'round_trip_ns_min': min(b['after']-b['before'] for b in brackets),
            'round_trip_ns_max': max(b['after']-b['before'] for b in brackets),
            'quantization_and_host_resolution_margin_ns': float(self.margin),
            'bracket_span_ns': brackets[-1]['after']-brackets[0]['before'],
            'pre_samples': 32, 'post_samples': 32, 'feasible_vertices': len(poly),
        }

    def bounds(self, tick):
        require(self.lo_tick <= tick <= self.hi_tick, 'clock extrapolation refused')
        values = [self.host0 + a*(tick-self.tick0) + b for a,b in self.poly]
        return min(values), max(values)

    def duration(self, first, last):
        require(last >= first, 'negative device duration')
        return [float((last-first)*a/1000000) for a in self.rate]


def merge(intervals):
    out = []
    for start, end in sorted(intervals):
        if end <= start:
            continue
        if out and start <= out[-1][1]:
            out[-1][1] = max(out[-1][1], end)
        else:
            out.append([start, end])
    return out


def overlap(unions):
    events = defaultdict(int)
    for spans in unions:
        for start,end in spans:
            events[start] += 1
            events[end] -= 1
    totals = {n: 0 for n in range(1, 5)}
    active = 0
    previous = None
    for tick, change in sorted(events.items()):
        if previous is not None:
            for n in range(1, active+1):
                totals[n] += tick-previous
        active += change
        require(0 <= active <= 4, 'overlap sweep invariant')
        previous = tick
    require(active == 0, 'unterminated overlap interval')
    return totals


def parse(text, expected_gpus=range(4)):
    data = defaultdict(lambda: {'meta': [], 'cal': [], 'sample': []})
    for line in text.splitlines():
        if not line.startswith('Q4TRACE '):
            continue
        _, kind, *items = line.split()
        require(kind in ('meta','cal','sample'), 'observer reported error/unknown record')
        values = {}
        for item in items:
            key, value = item.split('=', 1)
            require(key not in values, 'duplicate field')
            values[key] = int(value)
        gpu = values.pop('gpu')
        require(gpu in range(4), 'unexpected GPU')
        data[gpu][kind].append(values)
    require(set(data) == set(expected_gpus), 'required GPU observers missing/unexpected')
    return data


def analyze(data):
    cards, unions, positions = {}, [], set()
    for gpu in range(4):
        d = data[gpu]
        require(len(d['meta']) == 1, 'unique observer metadata required')
        m = d['meta'][0]
        require(m['version'] == 1 and m['stride'] == 16 and m['focus'] == 3 and
                m['windows'] >= 3 and m['capacity'] == 65536, 'observer version/geometry')
        require(m['dropped'] == 0 and m['count'] == len(d['sample']) <= m['capacity'], 'dropped/incomplete samples')
        clock = Clock(d['cal'], m['nominal_khz'], m['resolution_ns'])
        phases, compute = {}, []
        uncertainty = F(0)
        for s in d['sample']:
            require(s['window'] == 3 and s['end'] >= s['begin'], 'sample window/ticks')
            positions.add(s['pos'])
            for field in ('begin','end'):
                lo, hi = clock.bounds(s[field]); uncertainty = max(uncertainty,hi-lo)
            if s['kind'] == 0:
                require(s['begin'] == s['end'] and s['cols'] == 8, 'phase representation')
                key = (s['group'],s['variant'])
                require(key not in phases, 'duplicate phase')
                phases[key] = s['begin']
            else:
                require(s['kind'] == 1 and s['variant'] in (0,1) and s['group'] in range(4) and
                        s['block'] >= 0 and s['block'] % 16 == 0 and s['n_in'] > 0 and s['n_in'] % 32 == 0 and
                        s['n_out'] > 0 and s['cols'] in range(1,9) and s['rows'] in (1,2,4,8), 'compute representation')
                require(s['begin'] < s['end'], 'zero-duration compute is not evidence')
                compute.append(s)
        expected = {(-1,0),(-1,6)} | {(g,p) for g in range(4) for p in range(1,6)}
        require(set(phases) == expected, 'complete phase coverage required')
        ordered = [phases[-1,0]] + [phases[g,p] for g in range(4) for p in range(1,6)] + [phases[-1,6]]
        require(all(a < b for a,b in zip(ordered,ordered[1:])), 'phase order')
        require({s['group'] for s in compute} == set(range(4)), 'compute coverage in every group required')
        interiors = []
        for s in compute:
            require(phases[s['group'],3] <= s['begin'] < s['end'] <= phases[s['group'],4], 'compute outside armed phase')
            # Rounding moves inward too. The full phase envelope is NEVER fed
            # into overlap(). Multiple CTAs on one GPU are unioned first.
            first = math.ceil(clock.bounds(s['begin'])[1])
            last = math.floor(clock.bounds(s['end'])[0])
            if last > first:
                interiors.append([first,last])
        unions.append(merge(interiors))
        groups = []
        for g in range(4):
            groups.append({name:clock.duration(phases[g,p],phases[g,p+1])
                           for p,name in ((1,'wait_ms_bounds'),(2,'payload_ms_bounds'),
                                          (3,'compute_envelope_ms_bounds'),(4,'publish_ms_bounds'))})
        cards[str(gpu)] = {'clock':clock.report,'maximum_endpoint_uncertainty_ns':float(uncertainty),
            'record_count':m['count'],'dropped':m['dropped'],'compute_samples':len(compute),
            'samples_with_nonempty_conservative_interior':len(interiors),'groups':groups,
            'stage_ms_bounds':clock.duration(phases[-1,0],phases[-1,6]),
            'entry_ms_bounds':clock.duration(phases[-1,0],phases[0,1]),
            'tail_ms_bounds':clock.duration(phases[3,5],phases[-1,6]),
            'conservative_compute_union_ns':unions[-1]}
    require(len(positions) == 1, 'cross-GPU window positions differ')
    durations = overlap(unions)
    return {'schema':'qwen4.micro-compute-timeline.v1','status':'VALID_DIAGNOSTIC',
            'position':positions.pop(),'width':8,'focus_T8_window':3,'cards':cards,
            'conservative_compute_overlap_ms_at_least':{str(k):v/1000000 for k,v in durations.items()},
            'four_gpu_overlap_proven':durations[4] > 0,
            'scope':{'compute':'Sampled Q8 wave CTA dot/reduce/write bodies; LDS preload excluded',
                     'not_total_occupancy':True,'not_continuous_instruction_issue':True,
                     'phase_envelopes_do_not_prove_useful_overlap':True,
                     'clean_speed_claim':False,'original_vs_diagnostic_OFF_ON_controls_required':True}}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--log',type=Path,required=True)
    ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--calibration-only',action='store_true',help='synthetic probe on one masked logical GPU0; no model/overlap claim')
    args = ap.parse_args()
    raw = args.log.read_bytes()
    if args.calibration_only:
        data = parse(raw.decode(),[0])[0]
        require(len(data['meta']) == 1, 'unique probe metadata')
        meta = data['meta'][0]
        require(meta['windows'] == 4 and meta['count'] == len(data['sample']) == 30 and
                meta['dropped'] == 0, 'synthetic probe log coverage')
        clock = Clock(data['cal'],meta['nominal_khz'],meta['resolution_ns'])
        for s in data['sample']:
            require(s['window'] == 3 and s['pos'] == 2048, 'probe focus identity')
            clock.bounds(s['begin']); clock.bounds(s['end'])
        result = {'schema':'qwen4.micro-calibration-component.v1','status':'PASS_CALIBRATION_GRAPH_LOG',
                  'clock':clock.report,'records':30,'dropped':0,'model_or_overlap_claim':False}
    else:
        result = analyze(parse(raw.decode()))
    result['input_sha256'] = hashlib.sha256(raw).hexdigest()
    args.out.write_text(json.dumps(result,indent=2,sort_keys=True)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k != 'cards'},sort_keys=True))


if __name__ == '__main__':
    main()
