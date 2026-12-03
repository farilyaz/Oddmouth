<p align="center">
  <img src="docs/logo.svg" width="112" alt="Oddmouth logo">
</p>

<h1 align="center">Oddmouth</h1>

<p align="center">
  <b>Small model. Big mouth.</b><br>
  Free, open-source text to speech that runs on your own device.
</p>

<p align="center">
  Website: coming soon
</p>

## About

Most good text-to-speech sits behind an API, a subscription and a character quota. Oddmouth aims for the opposite: a tiny voice model you can train yourself, from scratch, and run offline, eventually right in the browser. Your text stays on your device, with no account and no limits.

It learns one natural, conversational voice for narration and developer or social-media videos. Every network is trained from random weights; nothing pretrained is used.

> **Status:** early. A first voice is training. No checkpoint has been released, and voice quality is still being worked on.

## Specs

| | |
|---|---|
| Size | 5.5M parameters: 3.1M acoustic model + 2.4M vocoder (OddCompact) |
| Acoustic model | Matcha-TTS-style transformer with conditional flow matching; learns its own phoneme timing |
| Vocoder | Fourier-based, driven by a predicted pitch, with an exact inverse transform |
| Audio | 22.05 kHz mono, 80 mel bands |
| Text | English, via espeak-ng phonemes |
| Training data | One speaker (default: DailyTalk male, ~9 h after trimming) |
| Training | Apple Silicon Mac at ~25% CPU, or a free cloud GPU ([kaggle/](kaggle/README.md)) |
| Runtime | Python, or ONNX in the browser (in development) |

## Models

| Name | Weights | Status |
|---|---|---|
| **odddude** | 32-bit, 14.6M parameters, ~63 MB as ONNX | First model, trained |
| **OddCompact** | 4-bit (8-bit input and output layers), 5.5M parameters, ~3.5 MB packed | Research model; first training run done, vocoder still training |

OddCompact trains with its weights already snapped to 4 bits, and its vocoder follows the voice's pitch to avoid the buzz of the first model. [Design and protocol](docs/compact-research.md)

## Quick start

Requires [uv](https://docs.astral.sh/uv/) and espeak-ng (`brew install espeak-ng`).

```bash
git clone https://github.com/farilyaz/Oddmouth.git && cd Oddmouth
uv sync
uv run python scripts/prepare_dailytalk.py                    # download and prepare the data
uv run python scripts/train.py --stage vocoder  --minutes 60  # odddude; add --config configs/oddcompact.json for OddCompact
uv run python scripts/train.py --stage acoustic --minutes 60
uv run python scripts/speak.py "Hey everyone, welcome back." --out outputs/hello.wav
```

More: [training guide](docs/training.md) · [data notes](docs/data.md) · [web demo](web/README.md)
