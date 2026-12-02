# Research directions for better, smaller voice models

**Objective.** Improve the naturalness, intelligibility and consistency of one conversational English voice while reducing the total learned parameters, weight bytes and inference work of the acoustic model and vocoder. Train all deployed networks from random initialization on the same speaker, within the 15M parameter cap. Compare models for local narration and interactive speech. Native desktop, mobile and browser runtimes are application case studies.

**Current evidence.** OddCompact has 5.41M learned inference parameters versus 14.56M for the larger architecture. The size and native CPU timing comparison used quantized random weights. The trained odddude pilot found excess frame-rate energy in real-mel resynthesis, better numerical convergence with midpoint at equal evaluation counts, and a bounded vocoder context sufficient to reproduce whole-clip output on eight development clips. Trained OddCompact naturalness, intelligibility and model-size trade-offs still need measurement. [Structural benchmark](compact-research.md) · [Trained pilot](research-extensions.md)

## 1. Remove frame-rate buzz while preserving the voice

**Hypothesis.** An explicit penalty on excess frame-synchronous energy can suppress the artifact with the existing vocoder capacity. The analysis hop is 256 samples at 22,050 Hz, giving a clock of about 86 Hz. Real speech can carry harmonics at the same frequencies, so an unconditional notch or suppression objective can remove part of the voice.

- **Diagnose.** Measure per-clip hop-coherent energy and prominence near clock harmonics. Use source waveforms, resynthesis from real mels, and vocoding from mels produced by a frozen acoustic model. Use exact inverse STFT of the original complex spectrum as a reconstruction control. Compare harmonic phases in source and frame-grid coordinates after controlled changes to frame origin. Keep windows, level and frame count aligned. Include syntheses of tones on, near and between grid harmonics and a voiced subset near the grid.
- **Intervene.** Train matched vocoders with the standard loss, multi-resolution STFT loss, and STFT plus a one-sided penalty on hop-coherent energy above the paired source. Choose the loss weight and margin on development clips. Compare against explicit phase supervision if the penalty survives the initial screen. Use longer evaluation windows than the shortest training crops to separate near-grid pitch from exact periodicity.
- **Extend.** If the evidence points to phase resets, compare losses on inter-frame phase differences or a phase-continuous excitation path. If the vocoder head is the capacity bottleneck, test different ranks for magnitude and phase while holding total parameters fixed.
- **Keep if** blinded listeners hear less buzz and naturalness improves or stays within a preset margin. Also require preservation of harmonic energy and voiced pitch on the near-grid subset. A lower comb score alone is insufficient.

The proposed contribution is an artifact-specific intervention and an evaluation that distinguishes machine periodicity from genuine voicing. Tonal-artifact analysis, shift-equivariant training and phase prediction have established precedents. [Upsampling artifacts](https://arxiv.org/abs/2010.14356) · [JenGAN](https://www.isca-archive.org/interspeech_2024/cho24b_interspeech.pdf) · [APNet](https://arxiv.org/abs/2305.07952)

## 2. Spend weight bits on the mistakes they prevent

**Hypothesis.** Speech-specific sensitivity can identify a better mixed-precision allocation than uniform precision or a hand-selected list of layers. This borrows activation-aware screening from LLM compression and adds outcomes that matter for speech.

- **Screen.** Perturb one weight group or module at a time on a trained development checkpoint. Measure duration rounding and omission risk in the text model, velocity and downstream speech errors in the acoustic flow, and comb energy plus spectral error in the vocoder. Compare ordering against activation-only salience and random allocation under the same allowance. Look for rank instability across phrases and seeds before relying on the ranking.
- **Train.** Compare uniform low-bit weights, hand-allocated mixed precision, and allocation guided by speech sensitivity. Start every reported QAT training arm from random initialization. Use the same architecture and frames seen. Match stored weight bytes including scale tables, metadata and fixed buffers. Report the separate cost of the loaded representation.
- **Extend.** Compare allocation across stages before tuning individual groups. If affine low-bit weights saturate, try learned scales, different group sizes or codebooks. Compare codebooks at equal total bytes and include decoding cost. If exact packing changes only storage, verify that synthesis tensors agree before comparing artifact sizes.
- **Keep if** the allocation improves listening or reduces a preset error category at equal bytes without degrading the other primary endpoints. Measure execution independently because fewer stored bits may still expand into the same runtime dtype.

[AWQ](https://arxiv.org/abs/2306.00978) · [Learned Step Size Quantization](https://arxiv.org/abs/1902.08153) · [Deep Compression](https://arxiv.org/abs/1510.00149)

## 3. Determine where the acoustic model needs fine time resolution

**Hypothesis.** Coarse attention can carry enough context for phrase timing, while the full-rate path preserves short consonants, voicing transitions and pauses. Pairing introduces a choice of frame origin that may affect these details.

- **Isolate.** Compare full-rate, half-rate and half-rate without the full-rate refinement. Report one comparison at similar parameter counts and another at similar inference work. Shift state, noise and conditioning by odd and even offsets, keep the original position coordinates, and score a shared interior with comparable context. Use the full-rate model as a control for shift effects unrelated to pairing.
- **Intervene.** If odd shifts produce a larger and perceptible error, train with randomized pair origin and compare with overlapping stride-two projections or a low-frequency mean path plus a high-frequency residual. Match model size and evaluate without averaging multiple passes.
- **Extend.** Compare where refinement happens, such as before the first coarse block or after the last one. If errors cluster at phone boundaries, try a cheap boundary-aware refinement or an auxiliary duration or voicing objective trained from the same recordings. Include its parameters if the head runs at inference.
- **Keep if** smaller or cheaper variants preserve intelligibility, pace and naturalness on the locked evaluation. Inspect short phones and word joins separately from average mel error.

Multirate processing already appears in efficient flow-based TTS. The proposed contribution is the frame-origin test and a controlled study of which local detail matters at a small single-speaker budget. [Matcha-TTS](https://arxiv.org/html/2309.03199v2) · [ZipVoice](https://arxiv.org/html/2506.13053v3)

## 4. Spend synthesis compute selectively

**Hypothesis.** Different phrases need different numbers of flow evaluations. This adapts the proposal-and-check intuition from speculative decoding to continuous acoustic generation, where the check is a heuristic.

- **Establish the fixed baseline.** Sweep Euler, midpoint and a nonuniform schedule with equal velocity evaluations and shared noise. Use a high-evaluation reference for numerical comparison and fixed recognition and human listening for actual speech quality.
- **Test adaptive work.** Check whether early Euler–midpoint disagreement predicts later audible or lexical errors on development clips. Compare against a length-only policy. Count evaluations used for probing, correction and fallback. Compare at matched mean work and similar p95 latency. Inspect error rates on difficult phrases so routing does not quietly discard the hard cases.
- **Extend.** Reuse fixed text-conditioning terms exactly before testing approximate feature reuse. Explore whether a nested-width decoder can share one set of weights across two quality modes. Jointly train both widths against the same ground truth and compare against independently trained models at their respective capacities.
- **Keep if** adaptive computation beats the best fixed policy on the quality–compute frontier. Standard autoregressive KV caching and token acceptance guarantees do not apply to this bidirectional flow.

[F5-TTS solver comparison](https://arxiv.org/html/2410.06885v3) · [Speculative decoding](https://arxiv.org/abs/2211.17192) · [MatFormer](https://arxiv.org/abs/2310.07707)

## 5. Improve the voice before shrinking it further

- **Conversational data coverage.** At equal training time, compare random one-speaker subsets with subsets covering rare phones, questions, longer pauses and a wider range of pitch movement. Match audio hours and quality for the selection comparison. Use separate nested subsets to measure the effect of additional hours. Audit duplicates and original dialogue membership before locking the evaluation. [DailyTalk](https://arxiv.org/abs/2207.01063)
- **Pacing and emphasis.** Compare predicted durations with training alignments on development clips to diagnose systematic compression of pauses and stress. Test a duration-loss variant or auxiliary pitch, energy and voicing supervision from the same audio. Compare with a deterministic feed-forward acoustic baseline trained on the same data to test whether flow helps natural variation at this scale. Evaluate multiple generations per prompt for variation and consistency. This path uses the recording-derived supervision without emotion tags.
- **Vocoder alternatives.** Sweep spectral head rank and channel width independently at the same sample rate. If Fourier capacity still limits size or voice quality, compare a small neural source-filter or differentiable DSP vocoder trained on the same recordings. Listen for weak consonants, breathiness and flatter voicing. Include the excitation and filtering cost in inference measurements. [LPCNet](https://arxiv.org/abs/1810.11846) · [Differentiable DSP vocoder](https://arxiv.org/abs/2401.10460)

## How to decide what belongs in the paper

1. **Freeze the comparison.** Establish a dialogue-audited test set and unseen narration prompts with questions, numbers, technical terms, names and multi-sentence passages. Train the compact reference and an appropriate larger control on the same speaker. Match data exposure, record total training compute, and use repeated seeds in the main comparisons.
2. **Establish the baseline quality frontier.** Plot blinded naturalness and intelligibility against total parameters, weight bytes and model compute. Report real-mel vocoding separately to locate failures. Include pauses, omissions and prosody breakdowns, plus representative failures.
3. **Run the highest-value interventions first.** Test the buzz loss and speech-aware precision independently. Run the frame-origin diagnostic alongside them. Move to adaptive inference or alternative architectures if the early results identify a limiting component.
4. **Validate application fit after model selection.** For narration measure steady render cost and consistency across paragraphs. For interactive speech measure time to first playable audio, p95 phrase latency and underruns. For constrained devices measure resident and peak memory with actual artifacts. Use identical audio prompts across backends and hold the core speech-quality comparison fixed.

A publishable result should identify which change improved an independent speech outcome, which resource it saved, and where the change failed. A smaller artifact at comparable quality, better speech at the same size, and a reproducible negative result can each support different claims. [Paper draft](oddmouth-paper-draft.md) · [Detailed pilot and protocols](research-extensions.md)

## Additional experiments for the next round

- **Learn a clock correction from other utterances.** Separate components whose phase stays fixed in source coordinates from components that rotate with the frame origin. Fit a single hop-long template on calibration clips and subtract it on other clips at the native origin. If a fixed template helps but starts to damage quiet sections, test a scalar predicted from frame energy or voicing. Compare fixed and conditioned corrections with the training-time loss. Include near-grid voiced clips, silence and a fixed-frequency notch control to detect collateral pitch removal.
- **Budget timing errors before adding flow capacity.** Compare predicted durations, predicted durations redistributed to match source length, and reference durations estimated by monotonic alignment. If only the last arm helps substantially, test a small duration model with a phrase-level pace term and a local residual, followed by constrained integer rounding that preserves the total. This factors speaking rate from which tokens should carry the available time. Ground-truth-derived durations are a diagnostic reference and depend on alignment quality. [FastSpeech 2](https://arxiv.org/abs/2006.04558)
- **Test whether the acoustic model and vocoder compound each other’s errors.** Cross acoustic precision and vocoder precision at matched total bytes. Compare the change from lowering both precisions with the sum of changes from lowering either alone. Repeat with source mel inputs to check whether the extra degradation enters through the acoustic interface. Use the crossed results to choose which stage gets spare bytes.
- **Train for realistic acoustic output errors.** Estimate small residuals between predicted and source mels on aligned training or development material. Mimic spectral tilt, bandwise bias and transient smoothing when training the vocoder, keeping the source waveform and timing fixed. Compare clean conditioning and equally strong unstructured noise. A successful variant should produce cleaner audio from predicted mels while retaining fidelity on real mels.

The [agent handoff](research-agent-plan.md) assigns these experiments, defines expected artifacts and gives the dependency order.
