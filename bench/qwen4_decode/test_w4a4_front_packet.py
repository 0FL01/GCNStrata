import json
import unittest

import w4a4_front_packet as packet


class LedgerTest(unittest.TestCase):
    def analyze(self,t,ab,**changes):
        iters=8 if t==512 else 100
        case={'width':t,'iterations':iters,'layer':0,'groups':16}
        rows=[{'kind':'timing','T':t,'round':i,'iterations':iters,'ms':ab} for i in range(3)]
        end={'status':'PASS_FRONT32_COMPONENT','profile':packet.build.MATH,'T':t,'layer':0,
             'original_gu_type':23,'original_down_type':13,'groups':16,'changed_words':1,'quality':False,
             'runtime_changed':False,'bulk_proxy':t==512,'original_capture_parity':t!=512,'GU_words':t*16*1024,
             'down_words':t*16*2048,'combine_words':t*4096,'image_bytes':1}
        rows.append(dict(end,**changes))
        return packet.analyze('\n'.join(map(json.dumps,rows)),case)

    def test_performance_separate(self):
        self.assertTrue(self.analyze(2,[1,.82,.83,1])['screen'])
        self.assertFalse(self.analyze(3,[1,.83,.88,1])['screen'])
        self.assertTrue(self.analyze(512,[1,.99,1.05,1])['screen'])
        self.assertFalse(self.analyze(512,[1,1.06,1.06,1])['screen'])

    def test_false_provenance(self):
        for t,changes in [(2,{'original_capture_parity':False}),(512,{'bulk_proxy':False}),
                          (3,{'GU_words':1}),(512,{'quality':True}),(3,{'original_gu_type':12})]:
            with self.subTest(t=t,changes=changes),self.assertRaises(RuntimeError): self.analyze(t,[1,1,1,1],**changes)

    def test_bad_timing(self):
        for vals in [[1,0,1,1],[1,float('inf'),1,1],[1,1,1]]:
            with self.assertRaises(RuntimeError): self.analyze(2,vals)
