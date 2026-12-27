import unittest
import torch
import numpy as np
from extract import summarize, controls, KEYS
from motar import from_logits, score_many, FIELDS
from detectors import stable_nts, score_one


class SimpleLaw(torch.nn.Module):
    def __init__(self, logits):
        super().__init__()
        self.lookup = torch.nn.Embedding.from_pretrained(logits)

    def get_input_embeddings(self):
        return self.lookup

    def forward(self, input_ids, use_cache=False, attention_mask=None):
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

    def test_published_only(self):
        # Re-score from per-token features to check both support and alignment.
        rng = torch.Generator().manual_seed(521)
        ids = torch.tensor([0, 3, 1, 12, 9, 1, 10, 0, 11], dtype=torch.long)
        z = torch.randn(19, 19, generator=rng)
        m = SimpleLaw(z).eval()
        measured = score_one(m, ids, legacy=False)
        features = from_logits(z[ids[:-1]], ids[1:])
        expected = dict(stable_nts(features), crc=float(score_many(features, [0, len(ids)-1])[0]))
        self.assertEqual(set(measured), set(expected))
        for k in measured:
            self.assertAlmostEqual(measured[k], expected[k], places=6)
