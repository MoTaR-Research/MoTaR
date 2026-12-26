import unittest
import torch
import numpy as np
from extract import summarize, controls, KEYS
from motar import from_logits, score_many, FIELDS
from detectors import stable_nts, cpd_one


class SimpleLaw(torch.nn.Module):
    def __init__(self, logits):
        super().__init__()
        self.lookup = torch.nn.Embedding.from_pretrained(logits)

    def forward(self, input_ids, use_cache=False):
        from types import SimpleNamespace

        return SimpleNamespace(logits=self.lookup(input_ids))


class ControlTests(unittest.TestCase):
    def test_trace_agreement(self):
        g = torch.Generator().manual_seed(996)
        for dtype in [torch.bfloat16, torch.float32]:
            z = torch.randn((29, 401), generator=g).to(dtype)
            y = torch.randint(0, 401, size=(29,), generator=g)
            y[0] = 0
            z[0, 0] = z[0, 1] = 6
            s = summarize(z, y, block=11)
            ref = from_logits(z, y, block=11)
            for k in FIELDS:
                np.testing.assert_array_equal(ref[k], s[:, KEYS.index(k)])
            calc = controls(s, 0.0)
            test = stable_nts(ref)
            np.testing.assert_allclose(calc[1:3], [test["meanstd"], test["eq7"]], atol=1e-6)
            self.assertEqual(s[0, KEYS.index("max_tie")], 2)
            self.assertEqual(score_many(ref, [0, 29]).shape, (1,))

    def test_cpd(self):
        g = torch.Generator().manual_seed(225)
        full = torch.randn(7, 11, generator=g)
        lookup = torch.randn(11, 11, generator=g)
        ids = torch.tensor([6, 3, 7, 7, 0, 5, 6, 3])
        m = SimpleLaw(lookup)
        got = cpd_one(m, ids, full, chunk=4)
        rows = full.double()
        diff = rows.log_softmax(-1) - lookup[ids[:-1]].double().log_softmax(-1)
        p = rows.softmax(-1)
        d = diff - (p * diff).sum(1)[:, None]
        expected = d[torch.arange(len(full)), ids[1:]].sum() / (p * d.square()).sum().sqrt()
        self.assertAlmostEqual(got, float(expected), places=5)
