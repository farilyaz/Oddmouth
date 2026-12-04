# Oddmouth: instructions for coding agents

- Repository: https://github.com/farilyaz/Oddmouth. Commit and push after every completed update; report a push failure explicitly.
- Keep claims honest: separate research from measured results. Never claim voice quality, speed or a trained model without evidence.
- Never commit audio, prepared features, checkpoints, model weights or secrets (`data/`, `runs/`, `weights/`, `outputs/` are ignored).
- Downloads: only when needed, at most 1,000,000,000 bytes per chunk. Stream sources and keep prepared data within the 1 GB managed cache (`oddmouth/cache.py`).
- CPU: keep jobs at or below ~20–30% of total CPU (`cpu_share` in `configs/oddmouth.json`, enforced by `oddmouth/throttle.py`). Target machine: M2 MacBook Air, 8 GB; avoid heavy jobs under memory pressure.
- Model scope: at most 15M deployed parameters. Every deployed network, including the vocoder, is trained from random weights on one speaker. No pretrained TTS/vocoder weights, fine-tuning, distillation or other-speaker data. Pretrained speech recognition is allowed only for offline data preparation.
- No emotion controls, tags or labels; learn natural delivery from the recordings.
- Voice: one natural, conversational male voice for narration and developer or social-media videos. The user rejected audiobook-style reading (Hi-Fi TTS / John Van Stan, Mark Nelson). Recording the user's own voice or hiring a voice actor is ruled out.
- Data: the default is the DailyTalk male speaker (docs/data.md); its commercial use is not cleared. On 2026-11-21 the user suggested using Dewayne Noel / Dry Creek Wrangler podcast audio as the dataset instead. That source has no verified training or voice licence and needs transcription and cleaning; do not publish weights trained on it or infer public-domain status.
- Keep the public README and docs short and practical for open-source readers; put no personal or historical research notes there.

## Models (2026-12-03)

The user wants exactly two models on the site: the old trained one and the new researched one. Train only OddCompact.

- **odddude** (`configs/oddmouth.json`): the old trained model, frozen at acoustic 150,000 / vocoder 254,222 (local `runs/`). Do not continue it; its configured `a2` run is not wanted.
- **OddCompact** (`configs/oddcompact.json`, run tag `oddcompact-v2`): the research model and the paper's subject. 5.47M parameters, 4-bit weights with 8-bit input/output layers, multirate flow decoder, pitch-clock vocoder (`PitchClockVocoder`), EMA weights, locked test split (`research_split`). Protocol: `docs/compact-research.md`; experiments: `docs/research-agent-plan.md`. Trains on Kaggle with `kaggle/oddcompact-train.ipynb`; private backup repo `oddcompact-checkpoints-seed17`. Do not look at the test split until the protocol is frozen.
  First Kaggle run (2026-12-03): acoustic finished at 200,000 (best total 36,000), vocoder at 151,715 of 400,000; a second session (2026-12-04) reached vocoder 297,197 (best 270,000), installed as `runs/oddcompact/vocoder/last.pt` with the earlier files kept as `*-0151715.pt` and exported as `acoustic-oddcompact-200k-0200000-v0297197`. Checkpoints are in local `runs/oddcompact/`, exported as `acoustic-oddcompact-{36k,200k}-…-v0150000`; A/B clips in `outputs/oddcompact-ab/`. Results: `docs/compact-research.md`. The user has not yet judged the voice.
- **oddsexyboi** (`configs/oddsexyboi.json`): retired before training; kept only as a size reference.

The Status and Next steps below predate this and are history for odddude, except the limits and data rules.

## Status (2026-11-21)

The user resumed work under these instructions. DailyTalk remains the default while source selection and listening approval are open.

The current goal is continuous staged training. Do not wait for feedback between parts. `scripts/train_in_parts.py` continues the existing DailyTalk checkpoints toward the configured caps and writes periodic localhost previews. Before launching another process, check the existing runner and its child, along with `runs/continuous.log` and `runs/continuous-status.json`. On 2026-11-21 the runner started from acoustic step 264 and vocoder step 560 on CPU. On 2026-11-22 (local time) it was restarted at acoustic 6,832 / vocoder 13,743 with `--vocoder-ratio 0.5` (two acoustic steps per vocoder step), because the user heard robotic speech and the acoustic model drives intelligibility. Restart it with the same flag; stop it with SIGINT so it saves. Later that day it was switched to `--only acoustic`; a vocoder test on MPS at `--cpu-share 0.10` ran 0.53 s/step using ~11% of one core. All training was paused on 2026-11-22 at acoustic 20,592 / vocoder 13,893 while the user moves training to Kaggle. Cloud path: `kaggle/oddmouth-train.ipynb` → `scripts/train_cloud.py` → `train.py --device cuda` (larger batches from `training.cuda`; the 0.30 CPU cap applies only on the Mac). First Kaggle run (2026-11-22/23, GPU T4 x2, HOURS=11): acoustic ~0.24 s/step, vocoder ~0.16 s/step; reached acoustic 105,700 / vocoder 144,600 (vocoder eval_mel_l1 0.106 at 142k), then the version failed at 21,356 s with no error in the log and Kaggle kept 0 B of output, so those checkpoints are lost. Cause unknown (host RAM, quota or a platform stop). Since then the runner backs up both last.pt files every 30 minutes to a private Hugging Face repo (`oddmouth/backup.py`, enabled by the Kaggle secret HF_TOKEN, which the user creates; never handle the token) and resumes from it; train.py logs host RAM. The backup refuses public repos: these weights must not be published. A later 11-hour Kaggle version (Version 6, T4 x2) finished; its acoustic checkpoint (step 150,000, the cap; saved 2026-11-27) is installed locally in `runs/acoustic/last.pt` (previous local one kept as `last-local-0020592.pt`) and exported as `acoustic-acoustic-0150000-v0013893`. Its vocoder checkpoint (step 254,222, saved 2026-11-27) is installed too (previous kept as `last-local-0013893.pt`); the pair is exported as `acoustic-acoustic-0150000-v0254222` and used by the main page. The user said the voice got worse after the vocoder swap. Measured on held-out clips: the new vocoder is better at mel L1 (0.097 vs 0.192 on real mels, 0.121 vs 0.201 on predicted) with no clipping, but both vocoders add a buzz at multiples of the 86 Hz frame rate (22050/256), 15–20 dB above neighbouring bins vs ~1 dB in real audio; the old one slightly more. The inverse STFT is exact, so the buzz is learned; the mel loss cannot see it. Pitch variation of generated speech is close to real (4.0 vs 4.5 semitones std), so the vocoder is the main suspect. Fix in place: multi-resolution STFT loss (`stft_loss_weight` 2.5) plus `eval_buzz_db` in vocoder evals (baseline 14.4 dB at 254,222 on the 8 eval clips); vocoder cap raised to 500k so the LR rises to ~1.1e-4 when continuing. Not yet trained with it. 2026-12-02: measured held-out loss of the speech model: 1.826 at 20,592 vs 1.890 at 150,000 (train 1.78 vs 1.42; duration 0.46 vs 0.50 held-out), so the 150k model overfits. New plan (user asked for a bigger overall run): fresh acoustic run tagged `a2` with transformer dropout 0.1, cap 200k, `best.pt` by held-out loss; vocoder continues from 254,222 to a 1M cap with the STFT loss and its own `best.pt`. Browser measurements on the M2 Air: 3.4 s of audio in 1.6 s, 14.5 s (41 words) in 4.7 s with WASM fp32; models total 63 MB. Dynamic int8 shrinks them to 19 MB and runs 1.6x faster in onnxruntime; the vocoder changes little (mel L1 0.037), the text model's durations shift, so keep text.onnx fp32. Low-bit experiment (post-training, weight-only, groups of 64, 150k/254k models; fp: held-out loss 1.890, vocoder mel error 0.098): fp16 29 MB same; 8-bit 15.5 MB 1.891/0.099 (lossless); 4-bit 8.3 MB 1.945/0.158; 3-bit 6.5 MB 2.066/0.264; 2-bit 4.7 MB broken. Keeping input/output layers at 8-bit and using per-group k-means at 3 bits: 9.7 MB total, 1.944/0.134. Listening clips in `outputs/lowbit-ab/`. Next idea: 3-bit quantization-aware training on our own checkpoints, and a browser loader that downloads packed N-bit weights and dequantizes them in JS into ONNX external data. Browser ideas not yet built: stream playback phrase by phrase, int8 flow and vocoder, fewer flow steps, a Web Worker, model caching, a longer text limit. A/B clips: `outputs/robotic-ab/` (real, real-mel resynthesis, TTS). Test pair of the old acoustic 20,592 with vocoder 254,222 exported from `runs/acoustic-local/`. Checkpoint zip for upload: `outputs/kaggle-upload/oddmouth-checkpoints.zip` (local, ignored). The user can audition exported checkpoint pairs at `http://localhost:3000/training/`. Keep checkpoints and audio local.

Done and pushed:
- 14.56M model in `oddmouth/model.py`: 8.61M Matcha-style acoustic model and 5.95M Vocos-style vocoder. Discriminators (2.85M) are used in training only.
- `scripts/prepare_dailytalk.py`, `scripts/train.py` (resumable, Ctrl-C safe, CPU-capped) and `scripts/speak.py`.
- 13 unit tests pass (`uv run python -m unittest discover -s tests`).
- Synthetic-data MPS smoke runs: acoustic ~0.8 s/step, vocoder ~1.2 s/step.

Local only (git-ignored; rebuild with `scripts/prepare_dailytalk.py`, ~16 min):
- `data/dailytalk/`: 9.2 h after trimming, 11,559 train and 148 eval clips, 772 MB.
- Median F0 of about 149 Hz (high end for a male voice).
- One unknown symbol, U+0303 (combining tilde).
- Two listening clips are in `outputs/`. **The user has not yet approved the voice.**

Waiting on the user:
1. **Data source:** keep DailyTalk, or add Dewayne Noel / Dry Creek Wrangler as a *private, local-only* dataset (agent recommendation: DailyTalk stays the public default).
2. **Code licence** for the repo (MIT or Apache-2.0 suggested). No LICENSE file exists yet.
3. Listening approval of the DailyTalk voice.

## Next steps, in order

1. **Extend the real-data benchmark.** Both stages completed six MPS updates and saved local checkpoints at the 25% CPU share. The smaller defaults and memory-mapped shards fit the short run. Profile data are summarized in `docs/training.md`; sustained and adversarial timings are open.
2. **Small fixes:**
   - Add U+0303 to `oddmouth/text.py` symbols (bump `SYMBOL_VERSION`; re-run prep).
   - Optionally make the vocoder stage skip loading unused acoustic data.
3. **Train the vocoder first.** Run `--stage vocoder` in sessions until `eval_mel_l1` plateaus and `runs/vocoder/samples/` sound clean. GAN losses start at step 2,000.
4. **Train the acoustic model.** Listen to `runs/acoustic/samples/`; check durations and alignment if speech is garbled. Then test `scripts/speak.py` on `docs/eval_prompts.tsv`.
5. **Browser:** export both generators to ONNX, test with ONNX Runtime Web (WASM, then WebGPU), and wire `web/` to real synthesis. Replace the macOS demo WAV only with real Oddmouth output.
6. **Release:** add the LICENSE the user picks. Publish weights only if the data licence allows; DailyTalk commercial use is not cleared.

If the user chooses Dry Creek Wrangler, write `scripts/prepare_dry_creek.py`:
- **Input:** the feed at https://feeds.megaphone.fm/dry-creek-wrangler.
- **Download:** one episode at a time via `oddmouth.cache.write_bounded` (≤1 GB per file), decoded with ffmpeg.
- **Transcription:** Whisper with word timestamps, offline preparation only, under the CPU cap.
- **Cleaning:** cut 2–10 s segments at pauses; drop intro/outro music, ads and other voices; split train/eval by episode.
- **Output:** the same shard format as DailyTalk (`acoustic-N.pt`, `waves-N.pt`, `manifest.json`), so `train.py` works unchanged.
- **Limits:** start with a 15–20 h subset. Keep it local and never publish weights trained on it. A permission-request draft to the creator is in git history (`VOICE_PERMISSION_REQUEST.md`, commit `cd4ed4d`). Do not send anything on the user's behalf.
