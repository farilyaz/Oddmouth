import sys
from pathlib import Path
import json
import unittest

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from oddmouth.audio import HOP, frame_pitch, mel_spectrogram
from oddmouth.model import (AcousticModel, Discriminators, FactorizedInverseSTFT, InverseSTFT, Vocoder,
                            build_vocoder, count, monotonic_alignment, path_from_durations, sequence_mask)
from oddmouth.text import VOCAB_SIZE, encode, BLANK

CONFIG = json.loads((ROOT / "configs/oddmouth.json").read_text())
ARCH = CONFIG["architecture"]


class ModelTest(unittest.TestCase):
    def test_deployed_model_fits_parameter_limit(self):
        total = count(AcousticModel(ARCH, VOCAB_SIZE)) + count(Vocoder(ARCH))
        self.assertLessEqual(total, CONFIG["parameter_limit"])

    def test_single_speaker_scratch_scope(self):
        scope = CONFIG["training_scope"]
        self.assertEqual(scope["speaker_count"], 1)
        self.assertFalse(scope["pretrained_tts_weights"] or scope["teacher_distillation"]
                         or scope["other_speaker_training_audio"] or scope["emotion_controls"])

    def test_inverse_stft_round_trip(self):
        x = torch.randn(2, HOP * 40) * 0.1
        padded = F.pad(x[:, None], (384, 384), mode="reflect")[:, 0]
        spec = torch.stft(padded, 1024, 256, 1024, torch.hann_window(1024), center=False, return_complex=True)
        y = InverseSTFT()(spec.real, spec.imag)[:, 0]
        self.assertLess((y - x).abs().max().item(), 1e-4)
        torch.testing.assert_close(FactorizedInverseSTFT()(spec.real, spec.imag)[:, 0],
                                   x, atol=1e-6, rtol=1e-5)

    def test_multirate_ignores_padding_for_odd_frame_count(self):
        cfg = json.loads((ROOT / 'configs/oddcompact.json').read_text())
        model = AcousticModel(cfg['architecture'], VOCAB_SIZE).eval()
        inputs = (torch.randn(1, 7, 80), torch.randn(1, 7, 80),
                  torch.randn(1, 7, model.decoder_width))
        with torch.no_grad():
            base = model.velocity(*inputs, torch.zeros(1), torch.ones(1, 7, dtype=torch.bool))
            extended = [F.pad(x, (0, 0, 0, 4), value=20.) for x in inputs]
            padded = model.velocity(*extended, torch.zeros(1), sequence_mask(torch.tensor([7]), 11))
        torch.testing.assert_close(padded[:, :7], base)
        self.assertEqual(padded[:, 7:].abs().sum().item(), 0)

    def test_steady_mel_repeats_every_hop_without_the_pitch_clock_only(self):
        torch.manual_seed(0)
        arch = json.loads((ROOT / 'configs/oddcompact.json').read_text())['architecture']
        mel = torch.randn(1, 80, 1).expand(1, 80, 120)
        middle = slice(40 * HOP, 80 * HOP)
        with torch.no_grad():
            plain = build_vocoder({**arch, 'pitch_clock': False}).eval()(mel)[0, 0]
            clock = build_vocoder(arch).eval()
            clock.head[1].bias[2 * clock.bins:] = -20  # silence the noise branch
            clock.pitch.weight.zero_()
            clock.pitch.bias.copy_(torch.tensor([0.0, 8.0]))  # 161 Hz, voiced
            clock.head[0].weight.zero_()
            tone, f0, _ = clock(mel, return_pitch=True)
        shifted = plain[middle.start + HOP:middle.stop + HOP]
        torch.testing.assert_close(plain[middle], shifted, atol=1e-4, rtol=1e-3)
        error = tone[0, 0, middle] - tone[0, 0, middle.start + HOP:middle.stop + HOP]
        self.assertGreater(error.square().mean() / tone[0, 0, middle].square().mean(), 0.1)
        measured, voiced = frame_pitch(tone[0, 0, middle][None])
        self.assertTrue(voiced[:, 4:-4].all())
        self.assertLess((measured[:, 4:-4] / f0[0, 0] - 1).abs().max().item(), 0.01)

    def test_frame_pitch_tracks_a_voiced_tone_and_ignores_noise(self):
        torch.manual_seed(0)
        t = torch.arange(HOP * 60) / 22050
        for hz in (85., 149., 290.):
            tone = sum(torch.sin(2 * torch.pi * hz * h * t) / h for h in range(1, 9))[None] * 0.1
            f0, voiced = frame_pitch(tone)
            self.assertTrue(voiced[:, 3:-3].all())
            self.assertLess((f0[:, 3:-3] / hz - 1).abs().max().item(), 0.02)
        self.assertLess(frame_pitch(torch.randn(1, HOP * 60) * 0.1)[1].float().mean().item(), 0.2)

    def test_mel_frames_match_samples(self):
        self.assertEqual(mel_spectrogram(torch.zeros(HOP * 37)).shape, (1, 80, 37))

    def test_alignment_is_monotonic_and_covers_every_token(self):
        torch.manual_seed(0)
        log_p = torch.randn(2, 6, 20)
        path = monotonic_alignment(log_p, torch.tensor([6, 4]), torch.tensor([20, 9]))
        for b, (n, t) in enumerate([(6, 20), (4, 9)]):
            self.assertTrue(torch.all(path[b, :n, :t].sum(0) == 1))
            self.assertTrue(torch.all(path[b, :n].sum(1) >= 1))
            self.assertEqual(path[b].sum().item(), t)
            tokens = path[b, :n, :t].argmax(0)
            self.assertTrue(torch.all(tokens.diff() >= 0) and torch.all(tokens.diff() <= 1))

    def test_path_from_durations(self):
        path, frames = path_from_durations(torch.tensor([[2, 1, 3]]), torch.ones(1, 3, dtype=torch.bool))
        self.assertEqual(frames.item(), 6)
        self.assertEqual(path[0].argmax(0).tolist(), [0, 0, 1, 2, 2, 2])

    def test_training_step_and_synthesis_shapes(self):
        torch.manual_seed(0)
        model = AcousticModel(ARCH, VOCAB_SIZE)
        tokens = torch.randint(3, VOCAB_SIZE, (2, 11))
        lengths, frames = torch.tensor([11, 7]), torch.tensor([40, 25])
        tokens = tokens * sequence_mask(lengths, 11)
        loss, parts = model.losses(tokens, lengths, torch.randn(2, 80, 40), frames)
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        model.eval()
        mel, out_frames = model.synthesize(tokens[:1], lengths[:1], steps=2)
        self.assertEqual(mel.shape[:2], (1, 80))
        wave = Vocoder(ARCH)(mel)
        self.assertEqual(wave.shape, (1, 1, mel.shape[-1] * HOP))
        self.assertEqual(len(Discriminators()(wave)), 8)

    def test_encode_interleaves_blanks(self):
        ids = encode("hə").tolist()
        self.assertEqual(ids[0], BLANK)
        self.assertEqual(ids[::2], [BLANK] * 3)


if __name__ == "__main__":
    unittest.main()
