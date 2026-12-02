# OddCompact research extensions

See the [model research roadmap](research-directions.md) for priorities, follow-up experiments and adoption criteria.

## Pilot measurements

Run `uv run python scripts/research_diagnostics.py` against local checkpoints and prepared features. The pilot used the existing full-precision odddude checkpoints (acoustic 150,000, vocoder 254,222), the first eight development clips with 120–260 source frames, and PyTorch 2.10 on one CPU thread of an M2 MacBook Air. These results motivate experiments on trained OddCompact checkpoints.

| Flow evaluations | Euler log-mel error | Midpoint log-mel error | Median CPU time, Euler / midpoint |
|---:|---:|---:|---:|
| 4 | 0.1062 | 0.0652 | 102 / 121 ms |
| 8 | 0.0610 | 0.0253 | 200 / 200 ms |
| 16 | 0.0330 | 0.0091 | 400 / 392 ms |

The table shows per-clip median log-mel mean absolute error against the same checkpoint at 64 midpoint evaluations with the same initial noise and token durations. The 64- and 128-evaluation references differ by 0.0009. Midpoint had lower error on all eight clips at each equal evaluation budget. CPU time covers acoustic synthesis with pretokenized input, one timed pass per clip and condition. Numerical convergence does not measure intelligibility or naturalness. Use `scripts/speak.py --solver midpoint --steps 4` for an eight-evaluation listening sample.

| Waveform, aligned interior | Hop-coherent energy | Comb prominence | Log-mel error vs source |
|---|---:|---:|---:|
| Real speech | 0.78% | 1.69 dB | — |
| Native vocoder origin | 4.90% | 14.56 dB | 0.099 |
| Average of four origins | 4.98% | 14.05 dB | 0.845 |

The four offsets were 0, 47, 101, and 173 samples. Averaging barely reduced comb prominence and substantially worsened spectral error. Finite-window controls returned 100% coherence for a sine on the grid, near zero for a sine between grid frequencies, and 0.88% for white noise. The pilot shows excess periodic energy in resynthesis, while the four-origin experiment leaves its phase behavior unresolved.

On the same clips, fixed mel chunks of 32, 64, and 128 frames reproduced whole-clip vocoding within a maximum absolute waveform difference of 0.00000275. The context was 23 mel frames per side (21 from convolutions plus 2 from overlap-add), using real neighboring frames and trimming the output. That is about 267 ms of future mel context at this frame rate. The measurement isolates vocoder boundary equivalence. Browser latency, memory, and listening results remain open.

## Research questions

### Follow-up phase and correction pilot

[Run the phase probe](../scripts/probe_vocoder_phase.py) with `uv run python scripts/probe_vocoder_phase.py`. The default is odddude's step-254,222 vocoder. For step 13,893 use `--vocoder runs/vocoder/last-local-0013893.pt`. Both runs used the same eight local development clips, eight sub-hop origins and a shared interior in source coordinates. The probe folds each signal into 256-sample cycles, takes their mean, and fits the resulting complex harmonic coefficients. It predicts each omitted origin using the other seven. It excludes harmonics with highly correlated source and grid predictors on any training fold, retaining 52 of harmonics 4 through 59. The source predictor has constant phase in source coordinates. The grid predictor rotates by the known frame-origin shift. The joint predictor fits both.

| Resynthesis | Source error | Grid error | Joint error |
|---|---:|---:|---:|
| Neural, step 13,893 | 1.1975 | 0.00085 | 0.00098 |
| Neural, step 254,222 | 1.1966 | 0.00306 | 0.00381 |
| Exact inverse from true complex spectra | 5.03 × 10⁻¹² | 1.1832 | 5.96 × 10⁻¹² |

Values are medians of held-out squared complex error divided by measured clock-bin coefficient energy. They measure prediction across frame origins, rather than the fraction of total waveform energy caused by the clock. Synthetic source-locked, grid-locked and mixed tones recovered the corresponding phase model. Exact inverse reconstruction matched the original waveform within 1.63 × 10⁻⁵ maximum absolute amplitude. On all eight clips at both checkpoints, the grid predictor fit the neural comb better than the source predictor. This narrows the diagnosis to output that follows the synthesis grid under the tested mel re-extractions. It leaves the responsible learned operation and perceptual effect of interventions open.

A single correction cycle fitted on the other seven development clips reduced median hop-coherent energy from 6.81% to 4.09% at step 13,893 and from 4.90% to 3.14% at step 254,222. Median comb prominence fell by 0.54 dB and 0.63 dB respectively. Log-mel error rose from 0.185 to 0.872 and from 0.099 to 0.772, worsening on every clip at both checkpoints. This rules against deploying the tested fixed subtraction based on this screen. A bounded energy- and voicing-conditioned correction and a targeted training loss remain separate hypotheses.

### 1. Can a targeted training loss reduce frame-rate buzz?

The vocoder emits 256 samples per mel frame. A waveform synchronized to that clock can repeat every 11.61 ms, producing tones at multiples of 86.13 Hz. The diagnostic averages hop-aligned cycles after removing DC and reports the energy of that mean cycle as a fraction of signal energy. Plot this alongside comb prominence in dB and listen to loudness-matched samples. Pitch can coincide with the grid, so compare each clip with its own source and test sustained near-grid pitch, off-grid pitch, and noise.

The first origin intervention averaged four resyntheses, which changed the mel observations and could cancel desired speech phase. The follow-up phase probe above predicts complex harmonic coefficients across origins and uses exact reconstruction as a control. Use both diagnostics on the compact vocoder before choosing and evaluating the loss.

Train equal-budget vocoders with the standard loss, multi-resolution STFT loss, and multi-resolution STFT plus a one-sided penalty for excess hop-coherent energy above the real clip. Use sufficiently long loss windows to resolve natural pitch near the grid. Compare on real and predicted mels. Keep the penalty only if blinded buzz preference improves and near-grid voiced clips retain pitch and harmonic energy. Add a phase-aware baseline if the targeted loss survives. The proposed contribution is the controlled diagnosis and training intervention on a Fourier vocoder. Prior work already studies tonal artifacts, shift equivariance and explicit phase losses. [Pons et al.](https://arxiv.org/abs/2010.14356) · [JenGAN](https://www.isca-archive.org/interspeech_2024/cho24b_interspeech.pdf) · [APNet](https://arxiv.org/abs/2305.07952)

### 2. How many acoustic evaluations are worth paying for?

Freeze each trained model. Compare Euler, midpoint, and a nonuniform Euler schedule at 2, 4, 8 and 16 evaluations per phrase with the same starting noise. Keep the high-budget reference for numerical convergence and use WER, paired listening and p95 latency to select a product default. A second experiment could assign work by utterance using predicted frame count and early velocity change. Charge any probe evaluations to the same budget and compare at equal mean work and p95 latency. Nonuniform schedules have precedent in F5-TTS. [F5-TTS](https://arxiv.org/html/2410.06885v3)

### 3. Does the half-rate acoustic path care where pairs start?

Shift the mel input, conditioning and noise by a frame, restore the alignment at the output, and score only the shared interior. Carry the original position coordinates through the shift so the absolute encoding does not masquerade as a block-boundary effect. Compare odd and even shifts with a full-rate control and inspect phones near boundaries. If odd shifts cause larger errors or audible glitches, train with randomized pair origins and compare with an overlapping stride-two projection at similar parameter and evaluation budgets. This isolates a consequence of frame pairing that aggregate mel error can hide.

### 4. Which bytes matter in a browser?

First encode the **same** quantized weights as rounded ONNX plus gzip and as true 3/4-bit groups with FP16 scales and offsets. Reconstruct identical tensors and compare the download size, unpack-to-session time, and WASM peak memory. Then use a fixed byte budget to trade precision between duration prediction, flow, vocoder and its spectral head. Use development clips to rank sensitivity to duration shifts and added comb energy. Retrain from random weights with the selected bit allocation to confirm the result. Mixed precision earns a place in the final model if it improves speech at equal transferred bytes after metadata and runtime overhead. Weight quantization combined with entropy coding has substantial precedent. [Deep Compression](https://arxiv.org/abs/1510.00149)

### 5. Can longer narration play sooner without audible joins?

Measure three paths on the same paragraphs: whole-phrase WAV, punctuation-based playback with prefetch in a worker, and context-cropped vocoder playback. For the vocoder, process a mel chunk with real neighboring frames and retain only its central samples. The acoustic model still uses phrase-level attention, so this can overlap playback with vocoding once phrase mels exist. The implementation trade-off is repeated convolution work around each join. Prototype convolution caching only if profiling identifies that work as a significant cost. Report time to first audio, peak memory, underruns and blinded seam ratings, with passages containing questions, lists, numbers and abrupt turns.

### 6. What makes a single-speaker dataset valuable?

At matched training compute, compare nested one-speaker subsets and compare uniform selection against coverage of phonemes, pause lengths and natural pitch movement. Match clip count, total time, and audio quality for the selection comparison. Freeze test dialogues before scoring any subset. Plot learning curves for intelligibility and paired judgments of conversational delivery. This tests whether better coverage helps more than adding similar clips under a storage or training budget.

## Figures and experiment order

1. **Vocoder diagnosis.** Show a spectrum and hop-folded energy plot for real audio, resynthesis, and the candidate loss. Add per-utterance paired results and a blinded preference interval.
2. **Quality per evaluation.** Plot WER and preference against evaluations per phrase, with exact median and p95 browser latency for Pareto points.
3. **Browser deployment.** Plot quality against actual transferred bytes and time to first audio. Annotate unpack time, peak memory, and underruns. Keep the devices and ORT execution provider visible.

Start with the existing-model diagnostics and a trained OddCompact pilot. Repeat the solver and vocoder tests on trained compact checkpoints before choosing interventions. Prioritize the vocoder loss and true packed transport after that screen. Run the remaining architecture and data studies if they address a measured bottleneck.
