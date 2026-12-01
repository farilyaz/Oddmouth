from pathlib import Path
import sys
import unittest

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from oddmouth.quant import LowBitWeights, bake, quantize, stored_bytes  # noqa: E402

SETTINGS = {'bits': 3, 'group': 64, 'keep_bits': 8, 'keep': {'test': ['1.']}}


class QuantTest(unittest.TestCase):
    def test_constant_group_quantizes_to_finite_values(self):
        torch.testing.assert_close(quantize(torch.zeros(63), 4, 64), torch.zeros(63))

    def test_each_group_uses_at_most_eight_levels(self):
        torch.manual_seed(0)
        w = torch.randn(32, 128)
        q = quantize(w, 3, 64)
        self.assertEqual(q.shape, w.shape)
        for group in q.reshape(-1, 64):
            self.assertLessEqual(len(torch.unique(group)), 8)
        self.assertLess(float((q - w).abs().mean()), float(w.abs().mean()))

    def test_swap_restores_weights_and_trains_the_full_precision_copy(self):
        torch.manual_seed(0)
        model = torch.nn.Sequential(torch.nn.Linear(64, 64), torch.nn.Linear(64, 64))
        original = [p.detach().clone() for p in model.parameters()]
        lowbit = LowBitWeights(model, SETTINGS, 'test')
        lowbit.apply()
        self.assertLessEqual(len(torch.unique(model[0].weight[0])), 8)
        model(torch.randn(4, 64)).square().mean().backward()
        lowbit.restore()
        for before, p in zip(original, model.parameters()):
            self.assertTrue(torch.equal(before, p))
            self.assertIsNotNone(p.grad)

    def test_bake_and_size(self):
        model = torch.nn.Sequential(torch.nn.Linear(64, 64), torch.nn.Linear(64, 64))
        full = sum(p.numel() for p in model.parameters()) * 4
        self.assertLess(stored_bytes(model, SETTINGS, 'test'), full / 3)
        bake(model, SETTINGS, 'test')
        self.assertLessEqual(len(torch.unique(model[0].weight[0])), 8)
        self.assertGreater(len(torch.unique(model[1].weight[0])), 8)  # kept at 8-bit


if __name__ == '__main__':
    unittest.main()
