import random
import unittest
from unittest.mock import Mock

from serve.nemo.engine import Engine
from serve.nemo.server import forecast_draws


class ForecastTest(unittest.TestCase):
    def test_seed_alignment(self):
        for seed in (0, 1, 191221, 2**63 - 1):
            original = random.Random(seed)
            ids = [original.getrandbits(63) for _ in range(4098)]
            hints = forecast_draws(random.Random(seed))
            for i in range(len(ids) - 2):
                self.assertEqual(next(hints), (ids[i], (ids[i+1], ids[i+2])))

    def test_wire(self):
        e = Engine.__new__(Engine)
        e._reset_prompt()
        e._exchange = Mock(return_value=('T', 1234))
        self.assertEqual(e.sample(1.,1.,0,27,0.,(31,35)),1234)
        e._exchange.assert_called_once_with('H 27 31 35')
        for t,p,k,m in [(.5,1,0,0),(1,.95,0,0),(1,1,1,0),(1,1,0,.005)]:
            with self.assertRaises(ValueError):
                e.sample(t,p,k,27,m,(31,35))
        self.assertEqual(e.position,1)
