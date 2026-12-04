# OddCompact research protocol

**Research question.** Can a single-speaker TTS model spend most of its acoustic compute on a shorter sequence, preserve the original frame grid for local detail, and reduce the cost of Fourier synthesis while retaining intelligibility and naturalness?

OddCompact keeps the existing 22.05 kHz feature pipeline, phoneme frontend, monotonic alignment and flow-matching objective. Its flow decoder packs pairs of adjacent frames, runs five attention blocks at half rate, then projects back to the original rate. A full-rate skip and depthwise refinement give the decoder access to detail discarded by the bottleneck. Odd-length and padded sequences retain their original boundaries. Each coarse layer computes approximately one quarter as many attention pairs as the same layer at full rate for long sequences. The decoder also uses fewer and narrower blocks.

The vocoder keeps the Vocos-style magnitude and phase representation. A rank-128 spectral head reduces the learned projection size. The inverse transform uses two radix-32 stages and weighted overlap-add. This removes the dense fixed Fourier basis from the graph. The factorization changes the arithmetic schedule of the inverse transform. The training recipe targets learned artifacts through the existing multi-resolution STFT loss, and held-out evaluations log frame-rate buzz alongside mel error.

The randomized initial models use a full-precision warmup, followed by group-of-64 affine weight-only QAT at 4 bits with selected projections at 8 bits. The choice trades a higher bit budget per weight for a smaller network. Browser export can gzip the resulting float ONNX graphs for transfer. The WASM runtime still operates on expanded graphs. The packed weight estimate excludes graph metadata and fixed buffers.

## Pitch-clock vocoder

**Why the buzz appears.** A vocoder that maps mel frames to spectra with a shift-equivariant network gives a steady mel the same spectrum in every frame. After overlap-add, its output must repeat every 256 samples, so it carries tones at multiples of 86 Hz whatever the voice's pitch. Real mels vary enough to soften this, but the pull toward the grid is structural. A unit test checks the repetition on untrained weights.

**Change.** A small head predicts pitch per frame. Its running sum is a phase clock. The bins near harmonic *m* take phase *m* × clock plus a learned residual, so a constant network output is a steady tone at the predicted pitch. A voicing value shapes the level between harmonics, and a second branch with random phase covers breath noise. Pitch is supervised by autocorrelation on the training audio. Harmonic-plus-noise synthesis and source-filter vocoders are established ideas; the question here is whether this fixes grid locking in a Fourier vocoder at about 2.4M parameters.

**First screen.** One seed, matched steps, batch 4, 32-frame segments, 8 development clips, full precision, GAN from step 2,000 (two sessions, resumed at 1,500). Buzz for real speech is about 1–2 dB.

| Step | Plain: mel L1 / buzz | Pitch clock: mel L1 / buzz |
|---:|---:|---:|
| 500 | 0.599 / 34.9 dB | 0.524 / 1.8 dB |
| 1,500 | 0.421 / 29.2 dB | 0.415 / 2.0 dB |
| 3,000 | 0.348 / 22.2 dB | 0.363 / 1.6 dB |
| 5,000 | 0.294 / 16.7 dB | 0.318 / 1.6 dB |

The clock removes the measured buzz early but has 8% higher mel error at step 5,000; random phase makes exact mel matching harder. At step 5,044, predicted pitch was within a semitone of the autocorrelation target on 79% of voiced frames (30 development clips). Vocoder time rose 4–9% in an interleaved ONNX comparison. These are short, undertrained runs without listening tests.

**First full run.** One seed on two T4 GPUs: acoustic 200,000 steps (complete), vocoder 151,715 of 400,000. Scores are the 4-bit, weight-averaged models on development clips, except odddude (32-bit, 14.56M parameters), which is shown for reference and used a different training recipe. The acoustic rows use 148 clips and the vocoder rows 40 clips from real mels. Scores on these development clips also picked the checkpoints.

| Acoustic, development | odddude | OddCompact 36k (best total) | OddCompact 200k |
|---|---:|---:|---:|
| Flow loss | 0.326 | 0.299 | **0.286** |
| Prior loss | 1.049 | **1.024** | 1.035 |
| Duration loss | 0.488 | **0.424** | 0.443 |
| Predicted / real length | 1.10 | **1.01** | 1.04 |

| Vocoder, real mels | odddude 254k | OddCompact 150k | Real |
|---|---:|---:|---:|
| Buzz, dB | 14.96 | 1.54 | 1.56 |
| Multi-resolution STFT loss | 1.302 | **0.902** | – |
| Log-mel L1 | **0.097** | 0.146 | – |
| Median pitch error, cents | 10.1 | 9.7 | – |
| Voiced frames within a semitone | 95.3% | 97.2% | – |

A second session continued the vocoder to step 297,197 of 400,000. On the same 40 clips, log-mel L1 fell from 0.146 (step 150,000) to 0.139 and STFT loss from 0.902 to 0.893, while buzz stayed at 1.52 dB on real mels and 1.40 dB on mels from the 200k acoustic model. Pitch stayed within a semitone on 97.4% of voiced frames.

The STFT loss was in OddCompact's training objective but not odddude's, and buzz and mel error can move in opposite directions. Listening tests and the locked test set are still unused.

**Split.** Training tail clips form a locked 200-clip test set, with 20-clip guards and training clips that repeat a held-out text removed (11,141 training, 148 development). The source has no dialogue IDs, so full dialogue separation cannot be proved.

**Averaged weights.** Both stages evaluate, save and ship an exponential moving average of the weights.

## Prior work and the contribution to test

- Matcha-TTS uses conditional flow matching, monotonic alignment and a downsampled decoder. It supports keeping the training objective and controlling compute through the decoder topology. [Matcha-TTS](https://arxiv.org/html/2309.03199v2)
- Zipformer demonstrates multirate speech processing in recognition. ZipVoice uses a multirate flow decoder for TTS at a different data scale. Its distillation results are outside this experiment. [Zipformer](https://arxiv.org/html/2310.11230), [ZipVoice](https://arxiv.org/html/2506.13053v2)
- Vocos predicts Fourier coefficients, and iSTFTNet investigates cheaper Fourier-based vocoding. OddCompact keeps the existing spectral grid and factorizes the inverse transform for export using real-valued operations. [Vocos](https://arxiv.org/html/2306.00814), [iSTFTNet](https://arxiv.org/abs/2203.02395)
- Learned Step Size Quantization gives evidence for low-bit training in vision. OddCompact uses affine min/max groups with a straight-through weight update. Learned scales and activation quantization are separate experiments. [Learned Step Size Quantization](https://arxiv.org/abs/1902.08153)

Position the contribution as an engineering combination for a constrained, single-speaker, browser-targeted setting. Individual ingredients have precedents. The empirical question is whether the combination moves the size, latency and quality trade-off for this setting. Avoid a priority claim about the individual techniques.

## Verified structural findings

These predate the pitch clock (now 5,474,982 parameters, 3.55 MB packed estimate). The following results use matched synthetic sequence lengths and random initial weights snapped to their configured quantization levels. Native ONNX Runtime CPU, one thread, 344 frames, median of ten timed calls after three warmups, M2 MacBook Air. The gzip figures sum three graphs and exclude runtime/frontend assets. Run `uv run --extra browser python scripts/benchmark_compact.py` to reproduce.

| Quantity | oddsexyboi architecture | OddCompact |
|---|---:|---:|
| Learned inference parameters | 14,562,915 | 5,408,291 |
| Estimated packed weight payload | 7.17 MB | 3.48 MB |
| Float ONNX graph bytes | 62.52 MB | 21.79 MB |
| Gzipped ONNX graph bytes | 30.90 MB | 12.01 MB |
| One flow evaluation | 71.80 ms | 13.86 ms |
| Vocoder evaluation | 60.14 ms | 25.41 ms |

Graph exports were checked against PyTorch at lengths different from the tracing inputs. The factorized inverse reconstructed a 1×-scale random waveform within approximately 0.0000008 maximum absolute error in a local STFT round trip. Two real-data CPU optimizer updates per stage exercised QAT and, for the vocoder, the adversarial and STFT branches. These experiments establish implementation feasibility. Trained compression ratios, real browser latency, intelligibility and naturalness require further evaluation.

## Experiment matrix

| Arm | Change | Question |
|---|---|---|
| Full-size reference | Train oddsexyboi with its existing recipe | What can the larger 3-bit network achieve? |
| Compact FP | Use the compact widths and heads with quantization removed | How much quality comes from the smaller topology alone? |
| Compact full rate | Start from Compact FP and turn off `multirate_flow` | What does pairing buy, at the cost of changing the pack/refine layers? |
| Compact 4-bit | Run the provided pilot | Does moderate QAT preserve the compact network's quality? |
| Compact 3-bit | Change only the main weight precision and train independently | Where does quality degrade with another bit removed? |
| Vocoder controls | Toggle the factorized inverse on identical weights for parity and speed. Train separate otherwise matched runs with and without the STFT loss for quality. | Which change affects cost, and which affects buzz? |

Give every arm and seed a distinct run tag, output directory and backup repository. Use at least three paired seeds for the main comparison. Match training data, batch construction, examples seen, optimizer schedule and selection rules for controlled comparisons. Also report a compute-matched comparison and total GPU-hours. Record the commit, package versions, feature manifest, checkpoint selection, solver steps, and whether QAT has begun. Save periodic measurements across the warmup transition. Start the primary comparison after quantization is active and use the same number of solver steps. Report 2/4/8 steps as a separate inference sweep.

The current tail-based holdout is a development split. Before paper runs, audit duplicate audio and group by original dialogue if identifiers are available. Freeze and publish a split manifest with independent development/test groups. If provenance cannot establish dialogue disjointness, report that limitation explicitly. Include conversational prompts with names, numbers, questions and longer sentences. Keep recordings and weights private under the dataset constraints.

## Measurements and paper structure

1. **Intelligibility and delivery.** Report WER/CER from a fixed offline evaluator, timing errors, omissions, pitch variation, and blinded, randomized paired preference for clarity and naturalness on held-out prompts. Report listener and utterance counts plus confidence intervals clustered by utterance and listener. Use loudness-matched listening files and the same prompts across models.
2. **Separate vocoder from acoustic errors.** Evaluate each vocoder on real held-out mels and on predicted mels from a fixed acoustic checkpoint. Report mel L1, multi-resolution spectral error, frame-rate buzz in dB, and clipping. Then compare complete independently trained systems. A quieter buzz statistic alone does not establish better speech.
3. **Measure deployment.** Record actual downloaded bytes including graph and runtime, expanded bytes, peak memory, time to first audio, and steady real-time factor on the same browser/device. Report cold and warm runs, phrase lengths, thread settings, and medians plus dispersion. Keep parameter count, weight storage estimates and actual transfer size in separate columns.
4. **Report failures and limits.** Include all seeds and failed runs, quality regressions on specific prompts, corpus size, single-speaker scope and variance across playback backends. Structure the results around the ablations and paired comparisons. A claim of “smaller and better” requires observed quality improvement or a prespecified noninferiority margin on the locked test set alongside smaller measured deployment size.

The [Kaggle notebook](../kaggle/oddcompact-train.ipynb) trains both stages on two GPUs and resumes across sessions. Check that each stage enters QAT and writes valid checkpoints.

See the [research extensions](research-extensions.md) for checkpoint diagnostics, follow-up experiments, and proposed figures.
