import math
from pathlib import Path
import sys
import unittest

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from oddmouth.audio import HOP, SR, frame_rate_buzz_db, multi_resolution_stft_loss  # noqa: E402


class StftLossTest(unittest.TestCase):
    def test_loss_is_zero_for_identical_audio_and_positive_otherwise(self):
        torch.manual_seed(0)
        real = torch.randn(2, 8192) * 0.1
        self.assertAlmostEqual(float(multi_resolution_stft_loss(real, real)), 0.0, places=5)
        self.assertGreater(float(multi_resolution_stft_loss(real * 0.5, real)), 0.1)

    def test_buzz_score_flags_frame_rate_tones(self):
        torch.manual_seed(0)
        noise = torch.randn(SR * 2) * 0.1
        t = torch.arange(SR * 2) / SR
        comb = sum(torch.sin(2 * math.pi * m * SR / HOP * t) for m in range(1, 60)) * 0.03
        self.assertLess(frame_rate_buzz_db(noise), 3)
        self.assertGreater(frame_rate_buzz_db(noise + comb), 10)


if __name__ == '__main__':
    unittest.main()
