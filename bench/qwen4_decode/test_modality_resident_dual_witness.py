import unittest
import modality_resident_dual_witness as D


def row(kind, **fields):
    return D.PREFIX+kind+' '+' '.join(str(k)+'='+str(v) for k,v in fields.items())


def sample():
    out = [row('PROFILE', policy=D.POLICY, text_leaf=D.PHASE, image_leaf=D.ORIGINAL, signal='validated_GENI',
               sticky='compatible_prefix', transition='full_cache_flush', storage='resident_dual', owners=4, disk_sessions='refused')]
    for layer in range(40):
        phase,orig,off,guard=D.geometry(layer); b=off+orig+guard
        out.append(row('DUAL_BANK',dev=layer//10,layer=layer,experts=256,slot_payload_bytes=b,phase_bytes=phase,
                       original_offset=off,original_bytes=orig,guard_bytes=guard,phase_fnv='1'*16,
                       original_fnv=('2' if off else '1')*16,unique_verified_bytes=b*256,full_byte_readback=1))
    out.append(row('DUAL_COMPLETE',policy=D.POLICY,owners=4,layers=40,experts=10240,dual_experts=6144,
                   shared_experts=4096,extra_gpu_bytes=sum(D.EXTRA),unique_verified_bytes=sum(D.DUAL_BYTES),
                   full_byte_readback=1,host_image_bytes=0))
    for dev in (3,1,2,0):
        out.append(row('DUAL_DEVICE_TABLE',dev=dev,layers=f'{10*dev}:{10*(dev+1)}',residents=2560,offsets=2560,init_readback=1))
    for dev in range(4):
        out.append(row('DUAL_READY_MEMORY',dev=dev,free_bytes=2**30,total_bytes=16*2**30,extra_gpu_bytes=D.EXTRA[dev],
                       floor_mib=768,configured_context=350000,filled_context=0))
    for dev in range(4):
        out.append(row('DUAL_VIEW_OWNER',generation=1,dev=dev,leaf=D.ORIGINAL,experts=2560,address_check=1,
                       startup_byte_proof=1,expert_h2d_bytes=0,expert_d2h_bytes=0))
    out.extend([row('DUAL_VIEW_COMPLETE',generation=1,owners=4,experts=10240,graphs='recaptured',startup_byte_proof=1,
                    expert_h2d_bytes=0,expert_d2h_bytes=0),
                row('TRANSITION',policy=D.POLICY,generation=1,**{'from':D.PHASE,'to':D.ORIGINAL},owners=4,experts=10240,
                    graphs='recaptured',cache='flushed',checkpoints=0,parked=0,ms=12.4,request_prefill_accounted=1),
                row('REQUEST',policy=D.POLICY,generation=1,leaf=D.ORIGINAL,images=1,compatible_prefix=0)])
    return out


def parse(lines):
    w=D.Witness()
    for line in lines: w.feed(line)
    return w.result()


class WitnessTest(unittest.TestCase):
    def test_exact_ready_and_switch(self):
        data=parse(sample())
        self.assertEqual(len(data['banks']),40)
        self.assertEqual([x['dev'] for x in data['device_tables']],list(range(4)))
        self.assertEqual(data['views'][0]['complete']['expert_d2h_bytes'],0)
        self.assertEqual(len(parse(sample()[:50])['requests']),0)

    def test_reject_stale_wrong_extent_or_partial_observations(self):
        rows=sample()
        for idx,text in [(0,'resident_dual'),(1,'original_fnv='+'1'*16),(9,'guard_bytes=256'),
                         (45,'init_readback=1'),(48,'floor_mib=768'),(50,'address_check=1'),
                         (54,'expert_d2h_bytes=0'),(55,'cache=flushed')]:
            with self.subTest(idx=idx,text=text):
                bad=rows[:]
                self.assertIn(text,bad[idx])
                bad[idx]=bad[idx].replace(text,text+'0')
                with self.assertRaises(RuntimeError):parse(bad)
        for bad in (rows[:49], rows[:-1], rows[:50]+rows[51:], rows+[row('BANKS_COMPLETE',generation=1)]):
            with self.assertRaises(RuntimeError):parse(bad)

if __name__=='__main__': unittest.main()
