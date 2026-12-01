# Training Oddmouth

## Model

Oddmouth has two networks, trained separately and both from random weights.

```
text ─▶ espeak-ng phonemes ─▶ [ acoustic model ] ─▶ mel spectrogram ─▶ [ vocoder ] ─▶ audio
```

| Part | Design | Parameters |
|---|---|---:|
| Text encoder | 4 transformer blocks, width 192 | 1,820,928 |
| Duration predictor | 2 conv layers, predicts frames per phoneme | 222,529 |
| Flow decoder | 8 transformer blocks, width 256, conditional flow matching | 6,499,664 |
| Other projections | | 64,848 |
| **Acoustic model** | Based on [Matcha-TTS](https://arxiv.org/abs/2309.03199) | **8,607,969** |
| **Vocoder** | Based on [Vocos](https://arxiv.org/abs/2306.00814): 6 ConvNeXt blocks, width 384, predicts STFT magnitude and phase | **5,954,946** |
| **Total shipped** | | **14,562,915** |
| Discriminators | Training only, never shipped: 5 period + 3 spectrogram discriminators ([HiFi-GAN](https://arxiv.org/abs/2010.05646)-style) | 2,846,344 |

Design choices that keep training fast on a laptop:

- **Alignment is learned during training.** Monotonic alignment search matches phonemes to frames, so no external forced aligner is needed.
- **Batches are sized by audio length.** On an 8 GB Mac the acoustic default targets 1,024 padded mel frames and at most four clips. The vocoder uses four segments of 8,192 samples.
- **The vocoder predicts a spectrogram and inverts it** with a fixed transposed convolution (an exact inverse STFT). This avoids slow upsampling stacks and complex-number operations, so it runs on Apple's GPU (MPS) and can be exported to ONNX.

## Audio format

22,050 Hz mono, 80 mel bins (0–8 kHz), FFT 1024, hop 256, natural-log mel. A clip of `L` samples gives exactly `L / 256` frames. The acoustic model normalizes mels with training-set statistics stored inside the checkpoint.

## Running

```bash
uv run python scripts/prepare_dailytalk.py                   # once; resumable
uv run python scripts/train.py --stage vocoder  --minutes 60
uv run python scripts/train.py --stage acoustic --minutes 60
```

- **Resumable:** each run continues from `runs/<stage>/last.pt`, saves every 10 minutes and on Ctrl-C. Train in as many sessions as you like.
- **Listen as it learns:** the vocoder writes held-out reconstructions to `runs/vocoder/samples/` every 1,000 steps. Once a vocoder checkpoint exists, the acoustic stage writes text-to-speech samples to `runs/acoustic/samples/`.
- **Metrics:** `runs/<stage>/metrics.jsonl` logs losses, seconds per step and GPU memory.
- **CPU cap:** training limits compute threads and throttles toward an average `cpu_share` of total CPU. The default is 0.25 and overrides can go up to 0.30.
- **Options:** `--steps N` stops after N updates, `--device cpu` runs without MPS, `--run DIR` selects a run directory, and `--profile --log-every 1` prints stage timings.

Configured upper bounds are 200k acoustic and 1M vocoder steps. Both stages also save `best.pt`, the checkpoint with the best held-out score (`eval_loss` for the acoustic model, `eval_mel_l1` for the vocoder); listen to and export that one rather than `last.pt`. The acoustic model trains with dropout (`dropout` in its training config), because on about 9 hours of one speaker it otherwise starts memorizing: held-out loss rises while training loss keeps falling.

A `run` tag in a stage's training config starts a new run. `train.py` refuses to resume a checkpoint from another run, and `train_cloud.py` only resumes checkpoints whose tag matches.

Besides the mel loss, the vocoder trains with a multi-resolution STFT loss (`stft_loss_weight`). The mel loss is too coarse to notice a buzz at multiples of the frame rate (about 86 Hz) that the vocoder can otherwise learn. Each vocoder evaluation logs `eval_buzz_db`: real speech scores about 1–2 dB, and lower is better.

To run both stages in consecutive parts, use `uv run --extra browser python scripts/train_in_parts.py`. The runner finishes the vocoder reconstruction warmup first, then advances both stages toward their configured limits. It saves after each part and exports periodic browser previews. Use one runner at a time. Ctrl-C requests a save at the next update boundary. Progress is recorded in `runs/continuous-status.json`. `--vocoder-ratio 0.5` schedules one vocoder step per two acoustic steps, which focuses time on the acoustic model once the vocoder reconstructs well. `--only acoustic` trains one stage, so the other can run in its own process (for example the vocoder on MPS with `--cpu-share 0.10`).

## Training on a cloud GPU

`scripts/train_cloud.py` trains both stages in parallel on CUDA, with larger batches (`training.cuda` in the config). [`kaggle/`](../kaggle/README.md) has a ready-to-run notebook for Kaggle's free GPUs. On Kaggle's GPU T4 x2 the acoustic model ran at about 0.24 s/step and the vocoder at about 0.16 s/step. With `HF_TOKEN` set, checkpoints are also backed up every 30 minutes to a private Hugging Face repository, and the next session resumes from it.

## Generating speech

```bash
uv run python scripts/speak.py "Hey everyone, welcome back." --out outputs/hello.wav
uv run python scripts/speak.py --file script.txt --out outputs/video.wav --speed 1.05
```

Text is split into sentences and joined with short pauses, so any length works. `--steps` (flow steps, default 8) trades speed for quality; `--temperature` controls variation.

## Measured so far

| Check | Result |
|---|---|
| Unit tests | 13 passing |
| Acoustic smoke run, synthetic data, M2 Air MPS | ~0.8 s/step, ~150 MB GPU memory |
| Vocoder smoke run, synthetic data, batch 16 × 8,192 samples | ~1.2 s/step (before the GAN starts) |
| DailyTalk acoustic, M2 Air MPS | 6 updates, 1.37 s/update median, up to 215 MB allocated MPS memory at logging |
| DailyTalk vocoder, M2 Air MPS | 6 reconstruction updates, 0.41 s/update median, up to 130 MB allocated MPS memory at logging |

Both real-data runs used the default 25% CPU share and saved local checkpoints. The timing includes the first update. Alignment took 7–52 ms per acoustic update, and the CPU limiter took 1–33 ms. The short runs only establish that updates complete. Sustained throughput, adversarial training, convergence and voice quality still need measurement.

## Evaluation

[`eval_prompts.tsv`](eval_prompts.tsv) lists fixed sentences for listening tests. Check intelligibility on unseen text, timing, pronunciation of numbers and names, and stability on long passages.

## The 3-bit model (oddsexyboi)

`configs/oddsexyboi.json` trains the same network with low-bit weights (`quantization` in the config, code in `oddmouth/quant.py`). After a short full-precision start (`start_step`: 5k acoustic, 10k vocoder steps), every forward and backward pass uses each weight matrix snapped to 3 bits: 8 evenly spaced levels per group of 64 values, with a 16-bit scale and offset per group. The optimizer updates a full-precision copy, and evaluations, `best.pt`, listening samples and exports all use the 3-bit weights. The input and output layers stay at 8 bits, because they measured as the most sensitive. Packed, the model is about 7 MB (4.1 MB acoustic, 3.0 MB vocoder).

Rounding a finished full-precision model to 3 bits cost quality in our tests (held-out loss 1.890 to 2.066, vocoder mel error 0.098 to 0.264); training with the 3-bit weights from the start is meant to recover that. Whether it does is not measured yet.

