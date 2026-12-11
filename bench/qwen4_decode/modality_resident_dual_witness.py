"""Strict witnesses for the fixed four-owner R16 resident-dual successor."""
import math
import re

from modality_bank_witness import integer, need, PHASE, ORIGINAL

CONTROL = 'g16-g32pp-image-original-resident-dual'
POLICY = 'qwen4-expert-phase-image-original-resident-dual-v1'
PREFIX = 'QWEN4_MODALITY_'
EXTRA = (973209600, 4866048000, 4866048000, 973209600)
BASE_BYTES = (4966055936, 6039797760, 6039797760, 5922357248)
DUAL_BYTES = tuple(a + b for a, b in zip(BASE_BYTES, EXTRA))
READY_FLOOR_MIB = 768  # exact pinned config; unrelated to the host cache floor


def geometry(layer):
    if layer < 8:
        return 1835008, 1835008, 0, 0
    if layer < 32:
        return 2359296, 1900544, 2359296, 256
    return 2301952, 2301952, 0, 0


class Witness:
    def __init__(self):
        self.profile = False
        self.banks = []
        self.complete = None
        self.device_tables = []
        self.memory = []
        self.views = []
        self.requests = []
        self.transitions = []
        self.pending = []
        self.published = None
        self.leaf = PHASE
        self.generation = 0

    @property
    def ready(self):
        return bool(self.complete and len(self.device_tables) == len(self.memory) == 4)

    def feed(self, line, at=None):
        line = line.rstrip('\r\n')
        if not line.startswith(PREFIX):
            return
        marker = line.split(' ', 1)[0].removeprefix(PREFIX)
        def read(keys):
            pairs = [re.fullmatch(r'([a-z_][a-z_0-9]*)=([^\s=]+)', word) for word in line.split()[1:]]
            need(all(pairs), 'Malformed field in ' + marker)
            row = dict(pair.groups() for pair in pairs)
            wanted = keys.split()
            need(len(pairs) == len(wanted) and set(row) == set(wanted), 'Wrong field inventory in ' + marker)
            return row
        def nums(row, *keys):
            for k in keys:
                row[k] = integer(row[k])
            return row
        if marker == 'PROFILE':
            row = read('policy text_leaf image_leaf signal sticky transition storage owners disk_sessions')
            need(not self.profile and row == dict(policy=POLICY, text_leaf=PHASE, image_leaf=ORIGINAL,
                 signal='validated_GENI', sticky='compatible_prefix', transition='full_cache_flush',
                 storage='resident_dual', owners='4', disk_sessions='refused'), 'Wrong/duplicate resident dual profile')
            self.profile = True
        elif marker == 'DUAL_BANK':
            row = nums(read('dev layer experts slot_payload_bytes phase_bytes original_offset original_bytes guard_bytes '
                            'phase_fnv original_fnv unique_verified_bytes full_byte_readback'),
                       'dev', 'layer', 'experts', 'slot_payload_bytes', 'phase_bytes', 'original_offset', 'original_bytes',
                       'guard_bytes', 'unique_verified_bytes', 'full_byte_readback')
            l = len(self.banks)
            need(self.profile and not self.complete and l < 40 and row['layer'] == l and row['dev'] == l // 10,
                 'Expected canonical 40-layer startup inventory')
            phase, orig, off, guard = geometry(l)
            slot = off + orig + guard
            need(tuple(row[k] for k in ('phase_bytes', 'original_bytes', 'original_offset', 'guard_bytes',
                                       'slot_payload_bytes', 'experts', 'unique_verified_bytes', 'full_byte_readback')) ==
                 (phase, orig, off, guard, slot, 256, slot*256, 1), 'Wrong slot/payload/guard/readback extent')
            need(all(re.fullmatch(r'[0-9a-f]{16}', row[k]) for k in ('phase_fnv', 'original_fnv')) and
                 (off or row['phase_fnv'] == row['original_fnv']), 'Shared payload or digest witness differs')
            self.banks.append(row)
        elif marker == 'DUAL_COMPLETE':
            row = nums(read('policy owners layers experts dual_experts shared_experts extra_gpu_bytes '
                            'unique_verified_bytes full_byte_readback host_image_bytes'),
                       'owners', 'layers', 'experts', 'dual_experts', 'shared_experts', 'extra_gpu_bytes',
                       'unique_verified_bytes', 'full_byte_readback', 'host_image_bytes')
            need(not self.complete and len(self.banks) == 40 and row == dict(policy=POLICY, owners=4, layers=40,
                 experts=10240, dual_experts=6144, shared_experts=4096, extra_gpu_bytes=sum(EXTRA),
                 unique_verified_bytes=sum(DUAL_BYTES), full_byte_readback=1, host_image_bytes=0),
                 'Incomplete dual startup byte proof')
            need(tuple(sum(r['unique_verified_bytes'] for r in self.banks if r['dev'] == d) for d in range(4)) == DUAL_BYTES,
                 'Exact per-owner slot budget differs')
            self.complete = row
        elif marker == 'DUAL_DEVICE_TABLE':
            row = nums(read('dev layers residents offsets init_readback'), 'dev', 'residents', 'offsets', 'init_readback')
            d = row['dev']
            need(self.complete and not self.memory and 0 <= d < 4 and d not in [r['dev'] for r in self.device_tables] and
                 row == dict(dev=d, layers=f'{d*10}:{(d+1)*10}', residents=2560, offsets=2560, init_readback=1),
                 'Missing or duplicate actual device address table proof')
            self.device_tables.append(row)
        elif marker == 'DUAL_READY_MEMORY':
            row = nums(read('dev free_bytes total_bytes extra_gpu_bytes floor_mib configured_context filled_context'),
                       'dev', 'free_bytes', 'total_bytes', 'extra_gpu_bytes', 'floor_mib', 'configured_context', 'filled_context')
            d = len(self.memory)
            need(len(self.device_tables) == 4 and d < 4 and row['dev'] == d and row['extra_gpu_bytes'] == EXTRA[d] and
                 row['floor_mib'] == READY_FLOOR_MIB and row['configured_context'] == 350000 and row['filled_context'] == 0 and
                 READY_FLOOR_MIB*2**20 <= row['free_bytes'] <= row['total_bytes'] <= 16*2**30,
                 'Actual READY memory is missing, below unchanged floor, or misclassified')
            self.memory.append(row)
        elif marker == 'DUAL_VIEW_OWNER':
            row = nums(read('generation dev leaf experts address_check startup_byte_proof expert_h2d_bytes expert_d2h_bytes'),
                       'generation', 'dev', 'experts', 'address_check', 'startup_byte_proof', 'expert_h2d_bytes', 'expert_d2h_bytes')
            d = len(self.pending)
            wanted = ORIGINAL if self.leaf == PHASE else PHASE
            need(self.ready and self.published is None and d < 4 and row == dict(generation=self.generation+1, dev=d,
                 leaf=wanted, experts=2560, address_check=1, startup_byte_proof=1, expert_h2d_bytes=0, expert_d2h_bytes=0),
                 'Transition owner/address proof is missing, wrong leaf, or reports expert transport')
            self.pending.append(row)
        elif marker == 'DUAL_VIEW_COMPLETE':
            row = nums(read('generation owners experts graphs startup_byte_proof expert_h2d_bytes expert_d2h_bytes'),
                       'generation', 'owners', 'experts', 'startup_byte_proof', 'expert_h2d_bytes', 'expert_d2h_bytes')
            need(len(self.pending) == 4 and self.published is None and row == dict(generation=self.generation+1,
                 owners=4, experts=10240, graphs='recaptured', startup_byte_proof=1, expert_h2d_bytes=0, expert_d2h_bytes=0),
                 'View was not proven on all owners before graph recapture completion')
            self.published = {'complete': row, 'owners': self.pending}
            self.pending = []
        elif marker == 'TRANSITION':
            row = nums(read('policy generation from to owners experts graphs cache checkpoints parked ms request_prefill_accounted'),
                       'generation', 'owners', 'experts', 'checkpoints', 'parked', 'request_prefill_accounted')
            row['ms'] = float(row['ms'])
            want = ORIGINAL if self.leaf == PHASE else PHASE
            need(self.published is not None and not self.pending and row['policy'] == POLICY and row['generation'] == self.generation+1 and
                 (row['from'], row['to'], row['owners'], row['experts'], row['graphs'], row['cache'], row['request_prefill_accounted']) ==
                 (self.leaf, want, 4, 10240, 'recaptured', 'flushed', 1) and math.isfinite(row['ms']) and row['ms'] > 0 and
                 (not self.transitions or self.requests and self.requests[-1]['generation'] == self.generation),
                 'Transition accounting or cache isolation differs')
            self.leaf, self.generation = want, row['generation']
            self.views.append(self.published)
            self.published = None
            self.transitions.append(row)
        elif marker == 'REQUEST':
            row = nums(read('policy generation leaf images compatible_prefix'), 'generation', 'images', 'compatible_prefix')
            need(self.ready and self.published is None and not self.pending and row['policy'] == POLICY and
                 row['generation'] == self.generation and row['leaf'] == self.leaf and row['compatible_prefix'] in (0, 1) and
                 row['images'] in (0, 1) and (not row['images'] or self.leaf == ORIGINAL), 'Wrong request domain')
            self.requests.append(row)
        else:
            raise RuntimeError('Unexpected or legacy modality witness: ' + marker)
        return {'kind': marker, 'at': at}

    def result(self):
        need(self.ready and not self.pending and self.published is None and len(self.views) == len(self.transitions) and
             (not self.transitions or self.requests and self.requests[-1]['generation'] == self.generation),
             'Incomplete resident-dual witness')
        return {'banks': self.banks, 'complete': self.complete, 'device_tables': sorted(self.device_tables, key=lambda x:x['dev']),
                'ready_memory': self.memory, 'views': self.views, 'transitions': self.transitions, 'requests': self.requests}
