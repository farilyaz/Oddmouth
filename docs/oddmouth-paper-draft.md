# Oddmouth: Improving Speech Quality Under a Compact Model Budget

Working manuscript · December 2026

**Authors:** [add names and affiliations]

## Abstract

Small text-to-speech models must preserve pronunciation, pacing and natural voice quality with limited parameters and inference compute. We study Oddmouth, an English text-to-speech system trained from random initialization on recordings of one speaker. Its compact variant combines a half-rate flow decoder with full-rate detail refinement and a Fourier vocoder with a factorized spectral head. The compact architecture has 5.41 million learned parameters including its vocoder, compared with 14.56 million for the larger reference. In a separate development pilot on an earlier trained system, resynthesis had 4.90% hop-coherent energy versus 0.78% in the source speech, and midpoint integration reduced numerical error at equal model evaluations. These results motivate controlled studies of artifact reduction, temporal resolution and precision allocation. [Add the trained compact model’s listening, intelligibility and resource results after evaluation.]

## 1. Introduction

A voice generator does three jobs. It works out what sounds the text contains and how long to hold them, predicts a time–frequency representation of the speech, then turns that representation into a waveform. Each stage has a different failure mode. Duration errors can drop a syllable, a vocoder can add a steady buzz to otherwise intelligible speech, and reducing temporal resolution can blur a brief consonant or pause. A single parameter count or real-time factor hides those differences.

We study the one-speaker setting to hold speaker identity and recording conditions fixed. The target is conversational English for narration and developer or social-media videos, with local inference as a target application. All deployed neural components, including the vocoder, start with random weights. The deployed cap is 15 million learned parameters. The system learns delivery from speech and punctuation without emotion labels or controls.

**Research question.** Which parts of the acoustic model and vocoder need full temporal resolution or precision to preserve intelligibility, prosody and naturalness? How much quality can be gained at a fixed model size?

**Contributions to establish**

1. **A controlled accuracy and cost study of compact flow and Fourier synthesis.** Separate temporal compression, solver work, spectral head rank and inverse-transform cost through matched comparisons.
2. **An artifact diagnosis and targeted intervention.** Test whether hop-synchronized waveform energy explains audible buzz in a Fourier vocoder and whether an excess-energy loss improves listening preference without suppressing natural harmonics.
3. **Speech-aware compression.** Allocate precision using pronunciation, timing and waveform sensitivity. Test whether the allocation improves speech at equal model weight bytes, and measure runtime costs in downstream applications.

The architecture and pilot measurements support the setup for these contributions. Use the intervention and listening results to decide which can lead the final abstract. [Expanded research directions and decision criteria](research-directions.md)

## 2. Related work and positioning

| Precedent | What it contributes to the comparison |
|---|---|
| [Matcha-TTS](https://arxiv.org/html/2309.03199v2) and [ZipVoice](https://arxiv.org/html/2506.13053v3) | Flow matching, efficient acoustic decoding and multirate processing already have precedents. Oddmouth asks how they behave with one speaker, a much smaller end-to-end model budget. |
| [F5-TTS](https://arxiv.org/html/2410.06885v3) | Appendix B.4 already compares Euler, midpoint and Heun at equal evaluation counts with nonuniform Sway Sampling. The open question here is how the quality and latency trade-off changes at low budgets in a compact single-speaker model. |
| [LightSpeech](https://arxiv.org/abs/2102.04040) and [KittenTTS Web](https://github.com/KittenML/KittenTTS-web) | Compact acoustic modeling and on-device web synthesis are established directions. Compare total pipeline costs and specify whether a reported count includes the vocoder and frontend. |
| [Vocos](https://arxiv.org/html/2306.00814), [iSTFTNet](https://arxiv.org/abs/2203.02395) and [APNet](https://arxiv.org/abs/2305.07952) | Fourier synthesis, inexpensive inverse transforms and phase-aware supervision are established. The targeted clock-energy intervention is a candidate specific to the artifact observed here. |
| [Pons et al.](https://arxiv.org/abs/2010.14356) and [JenGAN](https://www.isca-archive.org/interspeech_2024/cho24b_interspeech.pdf) | Neural audio can exhibit tonal artifacts tied to resampling, and shift-aware training already exists. Evaluate frame-grid locking directly and use exact inverse reconstruction as a control. |
| [DailyTalk](https://arxiv.org/abs/2207.01063) and [RyanSpeech](https://arxiv.org/abs/2106.08468) | Conversational data and contextual evaluation matter. This study uses only DailyTalk's male speaker and predicts from the supplied text. |

## 3. System and experimental setup

**Acoustic model.** The phoneme encoder predicts a mel prior and token durations. Monotonic alignment supplies training targets. During generation, duration expansion gives per-frame conditioning and the flow solver moves a noise sample toward a mel spectrogram. OddCompact projects pairs of adjacent frames into a half-rate sequence for five attention blocks, then projects back and refines a full-rate residual. The coarse attention blocks have roughly one quarter as many attention pairs at long sequence lengths. The complete system's measured cost also includes embedding, projections, full-rate layers and repeated solver calls.

**Vocoder.** A ConvNeXt-style network predicts magnitude and phase on the 22,050 Hz audio grid with a 256-sample hop. A rank-128 spectral head reduces the learned projection. Two radix-32 transforms replace the dense fixed inverse Fourier basis, followed by weighted overlap-add. Compare dense and factorized inverse transforms by swapping only the inverse on identical spectral coefficients. Compare head ranks with independent training. Fixed inverse buffers count toward deployment bytes and memory even though they are excluded from learned parameter counts.

**Training and data.** Keep the source revision, prepared manifest, symbols, random seeds, optimization schedule and checkpoint selection fixed or explicitly report differences. Compact quantization-aware training (QAT) uses a full-precision warmup, affine groups of 64 weights and 4 bits for most weights, with selected projections at 8 bits. The preparation cache keeps all retained acoustic features and only a subset of training waveforms for vocoding. Count actual training frames per stage. Preserve a dialogue-disjoint test split and audit near-duplicate audio before training paper runs. The current tail holdout is a development split. Report whether dialogue IDs can be recovered and mark any residual overlap risk. DailyTalk's authors describe academic use and the source dialogue and recording terms need to be respected. Commercial use and release of the resulting voice are unconfirmed. [Preparation and provenance](data.md) · [DailyTalk paper](https://arxiv.org/abs/2207.01063)

## 4. Pilot results

### 4.1 Structural benchmark

The graphs use random initial weights snapped to their configured precision. Timings are medians at 344 frames on one native ONNX Runtime CPU thread on an M2 MacBook Air, after warmup. The transfer numbers cover the three model graphs.

| Quantity | Larger oddsexyboi architecture | OddCompact |
|---|---:|---:|
| Learned parameters, including vocoder | 14,562,915 | 5,408,291 |
| Estimated packed weight payload | 7.17 MB | 3.48 MB |
| Expanded float ONNX graphs | 62.52 MB | 21.79 MB |
| Gzipped float ONNX graphs | 30.90 MB | 12.01 MB |
| One flow evaluation | 71.80 ms | 13.86 ms |
| One vocoder evaluation | 60.14 ms | 25.41 ms |

Architecture, precision and inverse-transform implementation change together in this comparison. Use the ablations in Section 6 to attribute gains. The packed weight column is an estimate. The browser currently expands graph payloads and executes floating-point tensors. [Benchmark protocol](compact-research.md) · [Benchmark script](../scripts/benchmark_compact.py)

### 4.2 Diagnostics on trained odddude

The following measurements use eight development clips and the earlier full-precision odddude checkpoints at acoustic step 150,000 and vocoder step 254,222. They provide reference points for training and evaluating OddCompact.

- **Flow.** At 4, 8 and 16 velocity evaluations, median Euler log-mel errors against a shared-noise 64-evaluation midpoint reference were 0.1062, 0.0610 and 0.0330. Midpoint reached 0.0652, 0.0253 and 0.0091 at the same evaluation budgets. At eight evaluations, both took about 200 ms on one CPU thread. This measures numerical agreement with the model's own trajectory. Listening and word error are separate outcomes.
- **Buzz.** Native resynthesis had 4.90% hop-coherent energy and 14.56 dB comb prominence, versus 0.78% and 1.69 dB for real speech. Aligning and averaging four frame origins changed the comb score to 14.05 dB and increased median log-mel error from 0.099 to 0.845. The increase in spectral error rules out this average as a promising playback intervention. Re-extracting mels at each origin changes the input observations, leaving the phase relation to the grid unresolved.
- **Chunking.** With 23 real mel frames of context on either side, 32-, 64- and 128-frame central chunks matched whole-clip vocoding within 2.75 × 10⁻⁶ maximum absolute waveform error. Twenty-three frames are about 267 ms of mel context. With precomputed phrase mels those frames are already available. The context becomes a lookahead requirement for incremental mel generation.

[Diagnostic method and full tables](research-extensions.md) · [Runnable diagnostic](../scripts/research_diagnostics.py)

**Phase follow-up.** At vocoder steps 13,893 and 254,222, a predictor tied to the frame grid predicted held-out phases better than a source-tied predictor on all eight clips. Exact inverse reconstruction from true spectra showed the reverse. A fixed correction cycle estimated from other clips reduced hop-coherent energy but raised log-mel error on every clip at both checkpoints. These results motivate a training-time or signal-conditioned intervention. [Phase probe and controls](research-extensions.md#follow-up-phase-and-correction-pilot)

## 5. Candidate methods and transfers from LLM inference

### 5.1 Frame-clock energy as an artifact target

For hop length H, partition the DC-removed waveform into K rows of H samples. Average across rows, then divide the mean cycle's squared energy per sample by the waveform's mean squared energy per sample. Exact H-periodic energy accumulates in this statistic. In finite speech windows, natural pitch close to a harmonic of 22,050/256 Hz can also accumulate. Use equally long paired source windows and report coverage by pitch and voicing. Calibrate with synthetic tones on, near and between grid harmonics and with exact ISTFT resynthesis of the same held-out clips.

A candidate training term is `max(0, coherence(generated) − coherence(source) − margin)`, added to multi-resolution STFT supervision. Choose the margin and windows on development data. Inspect spectral peaks and blinded buzz and naturalness judgments. A loss that merely trades buzz for quieter or strained vowels fails the test. To diagnose phase separately, compare complex harmonic components before and after compensating for the known shift of each frame origin. Include a whole-hop shift control and measure energy and complex agreement on the same aligned interior.

### 5.2 Which ideas transfer?

| LLM or diffusion idea | Oddmouth experiment | Condition for adoption |
|---|---|---|
| **AWQ and GPTQ-style sensitivity** | Start from a trained development checkpoint to screen weight groups. Compare activation-only salience to changes in duration rounding, flow error by timestep and vocoder comb energy. Use that ranking to pick an 8-bit allowance for a fresh mixed-precision QAT run versus uniform low-bit and the existing hand-picked layers. | Improve test outcomes at equal bytes including scale tables and model metadata. Activation statistics alone may miss rare pronunciation or periodicity failures. [AWQ](https://arxiv.org/abs/2306.00978) · [GPTQ](https://arxiv.org/abs/2210.17323) |
| **Prefix caching and IO-aware execution** | Cache work proven invariant across solver calls. In the first decoder projection, split the already-quantized weight into the dynamic state part and the mel-prior part. Precompute the latter once with the conditioning and position terms. Benchmark this before more invasive fused attention or frame-buffer reuse. | Establish tolerance against the original graph, including odd-length and masked inputs. Keep gain only if repeated solver calls save wall time and avoid extra peak allocations. Standard autoregressive KV reuse is invalid for frame self-attention when the state changes at every solver call. [PagedAttention](https://arxiv.org/abs/2309.06180) · [FlashAttention](https://arxiv.org/abs/2205.14135) |
| **Speculative work and early exits** | Use the first flow velocity for a cheap Euler proposal. A midpoint correction provides a disagreement signal. Calibrate an utterance-level policy for spending remaining evaluations using that signal, predicted length and duration risk. Calculate all pilot and fallback calls in the budget. | Compare against the best fixed schedule at equal mean calls and similar p95 latency. Treat disagreement as a heuristic, not a guaranteed local error bound. Token accept/reject guarantees do not carry over to a continuous flow with bidirectional frames. [Speculative decoding](https://arxiv.org/abs/2211.17192) · [LayerSkip](https://aclanthology.org/2024.acl-long.681/) |
| **MatFormer-style elastic width** | Jointly train nested feed-forward slices at two widths on the same ground-truth flow objective. Preserve the duration and vocoder paths. Compare both modes against separately trained models with the same active widths. | Export graphs that execute the smaller slice directly. Report both active and shipped parameters and count duplicate graph bytes if separate binaries are required. Keep this as an extension after the fixed compact model works. [MatFormer](https://arxiv.org/abs/2310.07707) |
| **Cross-step feature reuse** | Screen for low-change residuals by layer and solver time. Reuse one candidate only after testing exact conditioning reuse. Compare to skipping the same computation with a cheaper solver and check diphthongs, plosives and uncommon words. | There must be surplus over the best simpler solver after graph splitting, cache transfers and error accumulation. With four to eight evaluations there are few chances to amortize the overhead. [Learning-to-Cache](https://arxiv.org/abs/2406.01733) · [Solver-aware caching](https://arxiv.org/abs/2610.03577) |
| **Codebooks and entropy coding** | Compare an affine packed format, the same codes compressed losslessly, and codebook-based QAT only if the simpler format leaves a worthwhile gap. Decode the same canonical scale and offset representation when checking payload parity. | Report compressed bytes, temporary unpack memory, time to first session and dtype used by kernels. A smaller download can still be a slower startup. [Deep Compression](https://arxiv.org/abs/1510.00149) · [AQLM](https://arxiv.org/abs/2401.06118) |

**Conditioning reuse sanity check.** Split the original projection into its two 80-bin input slices. Precompute `linear(prior, W_prior, bias) + condition + position` once, then add `linear(state, W_state)` and the timestep embedding on each evaluation. A one-thread PyTorch check on the two-update OddCompact acoustic checkpoint used synthetic batches of two at 127, 128 and 345 frames, including one shorter masked item per batch. Across eight timestep values the maximum final velocity difference was 1.55 × 10⁻⁶. At eight evaluations the split removes 43.75% of the original first projection's multiply-accumulates. The percentage covers that projection alone. Export, runtime overhead, memory and end-to-end latency remain to be measured.

The lowest-cost tests are fixed-budget solvers and exact conditioning reuse. Task-aware bit allocation and the clock-energy loss are stronger paper candidates if their perceptual results hold. Elastic models, speculative policies and approximate caches should earn a place through measured gains.

## 6. Main experiment and evaluation

| Research question | Comparison | Main result to report |
|---|---|---|
| Does temporal compression buy usable capacity? | Compact full-rate control, parameter-matched half-rate arm, and half-rate arm without full-rate refinement. Shift inputs, noise and aligned conditioning by odd and even numbers of frames while carrying original position coordinates. Score a shared interior. | Quality versus cost and a paired boundary-sensitivity analysis. Report exact parameter and compute mismatches. |
| How much solver work is needed? | Uniform Euler, midpoint and fixed nonuniform Euler at equal velocity evaluations on the same trained checkpoints and seeds. | WER and blinded preference versus evaluations and measured p95 render time. |
| Does the targeted loss improve speech? | Standard vocoder loss, multi-resolution STFT loss, and STFT plus excess clock-energy loss under matched training budgets. Add a phase-aware comparator if the targeted result holds. Compare source mels and one shared acoustic model's predicted mels. | Paired buzz preference and harmonic preservation, with comb and coherence metrics as diagnostics. |
| Does speech-aware precision improve quality at equal size? | Test full precision, uniform low-bit, hand-selected and speech-aware mixed-precision QAT under measured byte budgets. Use float ONNX with gzip versus packed weights expanded to identical tensors as a separate deployment comparison. | Speech quality and failure rates versus model bytes, with parity checks for the identical-weight comparison. Report startup and peak memory for deployment. |
| Does incremental playback help narration? | Whole phrase, phrase prefetch and contextual vocoder chunks over the same text. Keep phrase boundaries fixed for systems comparisons, then separately evaluate punctuation and lookahead. | Audio start, underruns per minute, peak memory and joins judged on multi-sentence scripts. |

Train at least three paired seeds for each central training comparison. Match frames seen and data splits, and report a separate GPU-hour-matched comparison if architecture costs differ. Use a development set for solver schedules, weights, margins and model selection. Freeze prompts, primary endpoints and acceptable quality deltas before opening the locked test set.

Measure WER and CER with the same pinned recognizer and normalized transcript rules. Report omission and acronym errors separately. For listening, randomize order, loudness-match samples and ask distinct questions about naturalness, intelligibility or buzz as appropriate. Report ties and counts, with confidence intervals that account for listeners and utterances. Include names, numbers, questions, technical phrases and paragraph-length narration. Automated MOS predictions can screen regressions, while the listening panel supplies the perceptual endpoint. [VoiceMOS Challenge](https://arxiv.org/abs/2203.11389)

Report total learned parameters, serialized weights with metadata, operations per generated second and resident memory. Compare native CPU inference first. Use representative native and browser backends to assess application fit. Record hardware, runtime, threads and cache state. For interactive speech, report median and p95 first-audio latency and underruns. For narration, report steady real-time factor and continuity across paragraphs. Mark peak memory unavailable where measurement is unsupported. For outside references, run pinned implementations on the same prompts and device. Treat listening comparisons between different voices as context and acknowledge speaker preference.

## 7. Results to fill, discussion and conclusion

| Figure or table | What it should answer |
|---|---|
| **Figure 1. Pipeline and compute.** Tensor lengths, learned parameter counts and compute by stage. | Where does the model spend parameters and operations? |
| **Figure 2. Artifact mechanism.** Matched spectra, cycle-folded waveforms, paired effects of each loss and a near-grid voiced subset. | Does the intervention remove machine periodicity while preserving speech harmonics? |
| **Figure 3. Quality versus model cost.** Word-error and preference confidence intervals against learned parameters, weight bytes and inference compute. | Which model changes improve the quality–size or quality–compute trade-off? |
| **Table 2. Trained ablations and failures.** [Fill with locked test data.] Include slow paths, audible regressions and seed variability. | Which individual change is responsible, and when does it fail? |

**Discussion draft.** The prototype separates three practical bottlenecks that aggregate metrics obscure. Numerical integration consumes repeated acoustic evaluations. A local vocoder can reconstruct valid audio chunks with bounded context while still generating grid-synchronized energy. Quantized weights can reduce transfer without changing the runtime arithmetic. [Discuss which effects held on fully trained OddCompact, whether the audible gains matched the measurements, and what differed by device.]

**Limitations.** This is an English one-speaker study, with limited source hours and a separate development-set pilot. State which conclusions survive the locked split and which rely on synthetic weights, source mels or a single runtime. Explain the uncertainty around dialogue overlap if source provenance is incomplete. The compactness benchmark and numerical diagnostics do not establish naturalness or a comparison to commercial voice services.

**Conclusion draft.** Compact TTS should be evaluated by which reductions in resolution, precision and inference work preserve the qualities listeners hear. [Insert the best measured trade-off and its uncertainty. State whether the paper's strongest outcome is a better model, an artifact intervention, or a characterization of costs.]

**Reproducibility.** Pin the code commit, prepared manifest fingerprint, published-safe split identifiers, configurations, package versions, device/backend, prompts, metric scripts and checkpoint selection rule. Report aggregate results and synthetic controls with the paper. Keep restricted recordings, generated previews and trained weights private. The local entry points are `uv run python scripts/research_diagnostics.py` and `uv run --extra browser python scripts/benchmark_compact.py`. [Compact protocol](compact-research.md) · [Data notes](data.md)
