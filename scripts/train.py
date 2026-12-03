"""Train one Oddmouth stage on a Mac or a CUDA GPU. Resumable; safe to stop with Ctrl-C.

    uv run python scripts/train.py --stage acoustic --minutes 60
    uv run python scripts/train.py --stage vocoder --minutes 60

Run one stage per process. Each run continues from runs/<stage>/last.pt if
present, saves every few minutes and on Ctrl-C, and writes listening samples
to runs/<stage>/samples/. All weights start random; nothing pretrained loads.
"""
import argparse
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import random
import signal
import shutil
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from oddmouth.audio import HOP, SR, frame_rate_buzz_db, mel_spectrogram, multi_resolution_stft_loss, pitch_loss  # noqa: E402
from oddmouth.data import collate, frame_batches, load_acoustic, load_waves, research_split  # noqa: E402
from oddmouth.model import AcousticModel, Discriminators, build_vocoder, count  # noqa: E402
from oddmouth.text import SYMBOL_VERSION, VOCAB_SIZE  # noqa: E402
from oddmouth.quant import LowBitWeights, bake  # noqa: E402
from oddmouth.throttle import CpuLimiter, limit_threads  # noqa: E402


def write_wav(path, wave):
    from scipy.io import wavfile
    path.parent.mkdir(parents=True, exist_ok=True)
    wavfile.write(path, SR, (wave.detach().float().cpu().clamp(-1, 1).numpy() * 32767).astype(np.int16))


def save_checkpoint(path, state, reserve):
    estimate = sum(v.numel() * v.element_size() for v in _tensors(state))
    if shutil.disk_usage(path.parent).free < reserve + 2 * estimate:
        raise RuntimeError('Not enough free disk to save while keeping the reserve')
    partial = path.with_suffix('.partial')
    torch.save(state, partial)
    os.replace(partial, path)


def _tensors(obj):
    if torch.is_tensor(obj):
        yield obj
    elif isinstance(obj, dict):
        for v in obj.values():
            yield from _tensors(v)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            yield from _tensors(v)


def schedule(warmup, total, floor=0.1):
    def factor(step):
        if step < warmup:
            return (step + 1) / warmup
        progress = min(1.0, (step - warmup) / max(1, total - warmup))
        return floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * progress))
    return factor


def sync(device):
    if device.type == 'mps':
        torch.mps.synchronize()
    elif device.type == 'cuda':
        torch.cuda.synchronize(device)


def memory(device):
    if device.type == 'mps':
        return torch.mps.current_allocated_memory()
    if device.type == 'cuda':
        return torch.cuda.memory_allocated(device)
    return None


def host_memory_mb():
    """This process's resident memory and the machine's available memory, in MB (Linux only)."""
    try:
        status = Path('/proc/self/status').read_text()
        rss = int(next(line for line in status.splitlines() if line.startswith('VmRSS:')).split()[1])
        info = Path('/proc/meminfo').read_text()
        available = int(next(line for line in info.splitlines() if line.startswith('MemAvailable:')).split()[1])
        return {'host_rss_mb': rss // 1024, 'host_available_mb': available // 1024}
    except (OSError, StopIteration, ValueError):
        return {}


def discriminator_loss(real, fake):
    return sum((r[0] - 1).square().mean() + f[0].square().mean() for r, f in zip(real, fake)) / len(real)


def generator_losses(real, fake):
    adversarial = sum((f[0] - 1).square().mean() for f in fake) / len(fake)
    pairs = [(a, b) for (_, ra), (_, fa) in zip(real, fake) for a, b in zip(ra, fa)]
    matching = sum(F.l1_loss(b, a.detach()) for a, b in pairs) / len(pairs)
    return adversarial, matching


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--stage', choices=['acoustic', 'vocoder'], required=True)
    parser.add_argument('--minutes', type=float, default=None, help='Stop and save after this long')
    parser.add_argument('--steps', type=int, default=None, help='Stop after this many more updates')
    parser.add_argument('--run', type=Path, default=None, help='Default: runs/<stage>')
    parser.add_argument('--data', type=Path, default=ROOT / 'data/dailytalk')
    parser.add_argument('--config', type=Path, default=ROOT / 'configs/oddmouth.json')
    parser.add_argument('--device', choices=['mps', 'cpu', 'cuda'], default=None)
    parser.add_argument('--fresh', action='store_true', help='Ignore an existing checkpoint (refuses to overwrite)')
    parser.add_argument('--log-every', type=int, default=25)
    parser.add_argument('--eval-every', type=int, default=1000)
    parser.add_argument('--seed', type=int, default=17)
    parser.add_argument('--cpu-share', type=float, default=None, help='Target CPU share, up to 0.30 on a Mac or CPU; up to 1.0 with --device cuda (default: 0.25)')
    parser.add_argument('--profile', action='store_true', help='Break down setup and synchronized step timings')
    args = parser.parse_args()

    stopping = False

    def request_stop(signum, frame):
        nonlocal stopping
        stopping = True

    signal.signal(signal.SIGINT, request_stop)
    signal.signal(signal.SIGTERM, request_stop)

    cfg = json.loads(args.config.read_text())
    stage_cfg, arch = cfg['training'][args.stage], cfg['architecture']
    device = torch.device(args.device or cfg['training']['device'])
    if device.type == 'mps' and not torch.backends.mps.is_available():
        raise RuntimeError('MPS unavailable; pass --device cpu')
    if device.type == 'cuda':
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA unavailable')
        # Cloud GPUs train with larger batches; see training.cuda in the config.
        stage_cfg = {**stage_cfg, **cfg['training'].get('cuda', {}).get(args.stage, {})}
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    run = args.run or ROOT / 'runs' / args.stage
    run.mkdir(parents=True, exist_ok=True)
    ckpt_path = run / 'last.pt'
    if args.fresh and ckpt_path.exists():
        raise FileExistsError(f'{ckpt_path} exists; choose another --run to start fresh')
    reserve = cfg['storage']['minimum_free_disk_bytes']
    share = args.cpu_share if args.cpu_share is not None else cfg['cpu_share']
    # The 0.30 cap protects the user's Mac; rented cloud GPU machines may use all cores.
    if not 0 < share <= (1.0 if device.type == 'cuda' else 0.30):
        parser.error('CPU share must be greater than zero and at most 0.30 (1.0 with --device cuda)')
    limit_threads(share)
    limiter = CpuLimiter(share)
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)

    setup_started = time.monotonic()
    splits, manifest = load_acoustic(args.data)
    if args.profile:
        print(json.dumps({'profile': 'load_acoustic', 'seconds': time.monotonic() - setup_started}), flush=True)
    if cfg['data_source'].get('test_clips'):  # the test part is never read during training
        splits = research_split(splits, cfg['data_source']['test_clips'], cfg['data_source']['guard_clips'])
    train, evaluation = splits['train'], splits['eval']
    if args.stage == 'acoustic':
        model = AcousticModel(arch, VOCAB_SIZE, dropout=stage_cfg.get('dropout', 0.0))
        model.mel_mean.copy_(torch.tensor(manifest['mel_mean']))
        model.mel_std.copy_(torch.tensor(manifest['mel_std']))
        disc = None
        optimizer = torch.optim.AdamW(model.parameters(), lr=stage_cfg['learning_rate'],
                                      weight_decay=stage_cfg['weight_decay'])
        warmup = stage_cfg['warmup_steps']
    else:
        model, disc = build_vocoder(arch), Discriminators()
        betas = tuple(stage_cfg['betas'])
        optimizer = torch.optim.AdamW(model.parameters(), lr=stage_cfg['learning_rate'], betas=betas)
        d_optimizer = torch.optim.AdamW(disc.parameters(), lr=stage_cfg['learning_rate'], betas=betas)
        wave_load_started = time.monotonic()
        waves = load_waves(args.data, manifest['shards'])
        if args.profile:
            print(json.dumps({'profile': 'load_waves', 'seconds': time.monotonic() - wave_load_started}), flush=True)
        train = [x for x in train if x['id'] in waves and x['mel'].shape[-1] >= stage_cfg['segment_frames']]
        evaluation = [x for x in evaluation if x['id'] in waves]
        if len(train) < stage_cfg['batch_size']:
            raise ValueError('Not enough waveform clips for the configured vocoder batch size')
        warmup = 0
    total_steps = stage_cfg['total_steps']
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, schedule(warmup, total_steps))
    d_scheduler = (torch.optim.lr_scheduler.LambdaLR(d_optimizer, schedule(0, total_steps))
                   if disc is not None else None)

    step, epoch, cursor = 0, 0, 0
    ema = None
    # A run tag in the config starts a new training run; checkpoints from another run are not resumed.
    run_tag = stage_cfg.get('run')
    best_metric = math.inf
    if ckpt_path.exists():
        state = torch.load(ckpt_path, map_location='cpu', weights_only=False)
        if state['stage'] != args.stage or state['architecture'] != arch:
            raise ValueError('Checkpoint stage/architecture differs from config')
        if state.get('run') != run_tag:
            raise ValueError(f'{ckpt_path} belongs to run {state.get("run")!r}, but the config starts run '
                             f'{run_tag!r}. Train into another --run folder.')
        best_metric = state.get('best_metric', math.inf)
        model.load_state_dict(state['model'])
        optimizer.load_state_dict(state['optimizer'])
        scheduler.load_state_dict(state['scheduler'])
        if disc is not None:
            disc.load_state_dict(state['discriminators'])
            d_optimizer.load_state_dict(state['d_optimizer'])
            d_scheduler.load_state_dict(state['d_scheduler'])
        ema = state.get('ema')
        step, epoch, cursor = state['step'], state['epoch'], state['cursor']
        torch.set_rng_state(state['torch_rng'])
        if device.type == 'cuda' and state.get('cuda_rng') is not None:
            torch.cuda.set_rng_state(state['cuda_rng'], device)
        random.setstate(state['python_rng'])
        del state
        print(f'resumed {args.stage} at step {step}', flush=True)
    model.to(device).train()
    if disc is not None:
        disc.to(device).train()
    optimizer_to(optimizer, device)
    if disc is not None:
        optimizer_to(d_optimizer, device)
    # A running average of the weights is what gets evaluated, saved as 'ema' and shipped.
    ema_decay = stage_cfg.get('ema_decay', 0.0)
    if ema_decay:
        ema = {name: (ema[name].to(device) if ema else p.detach().clone()) for name, p in model.named_parameters()}

    def update_ema():
        decay = min(ema_decay, (1 + step) / (10 + step))
        torch._foreach_lerp_(list(ema.values()), [p.detach() for p in model.parameters()], 1 - decay)

    def swap_ema():
        for name, p in model.named_parameters():
            p.data, ema[name] = ema[name], p.data

    # Low-bit models (configs with a "quantization" section) train with low-bit weights in every
    # forward and backward pass after a short full-precision start; see oddmouth/quant.py.
    quantization = cfg.get('quantization')
    lowbit = LowBitWeights(model, quantization, args.stage) if quantization else None
    lowbit_from = quantization['start_step'][args.stage] if quantization else 0

    def checkpoint(path=ckpt_path):
        state = {'stage': args.stage, 'architecture': arch, 'symbol_version': SYMBOL_VERSION, 'run': run_tag,
                 'best_metric': best_metric, 'model_name': cfg.get('name'), 'quantization': quantization,
                 'model': model.state_dict(), 'optimizer': optimizer.state_dict(),
                 'scheduler': scheduler.state_dict(), 'step': step, 'epoch': epoch, 'cursor': cursor,
                 'torch_rng': torch.get_rng_state(), 'python_rng': random.getstate(),
                 'data': {'hf_repo': manifest['hf_repo'], 'hf_revision': manifest['hf_revision']},
                 'saved_utc': datetime.now(timezone.utc).isoformat(),
                 'initialization': 'random; no pretrained weights'}
        if ema_decay:
            state['ema'] = ema
        if device.type == 'cuda':
            state['cuda_rng'] = torch.cuda.get_rng_state(device)
        if disc is not None:
            state.update(discriminators=disc.state_dict(), d_optimizer=d_optimizer.state_dict(),
                         d_scheduler=d_scheduler.state_dict())
        save_checkpoint(path, state, reserve)

    @torch.no_grad()
    def evaluate():
        model.eval()
        if ema_decay:
            swap_ema()
        if lowbit is not None and step >= lowbit_from:
            lowbit.apply()  # measure the low-bit model that would ship
        with torch.random.fork_rng(devices=[device] if device.type == 'cuda' else []):
            torch.manual_seed(2026)
            if args.stage == 'acoustic':
                losses = []
                eval_batches = frame_batches(evaluation, stage_cfg['batch_frames'],
                                             stage_cfg['max_batch'], 2026)
                for indices in eval_batches:
                    batch = collate([evaluation[i] for i in indices], device)
                    losses.append(float(model.losses(*batch)[0]))
                result = {'eval_loss': float(np.mean(losses))}
                vocoder_ckpt = run.parent / 'vocoder/last.pt'  # sibling run, e.g. runs/vocoder
                if vocoder_ckpt.exists():
                    sample = evaluation[0]
                    mel, _ = model.synthesize(sample['tokens'][None].long().to(device),
                                              torch.tensor([len(sample['tokens'])], device=device),
                                              steps=cfg['training']['synthesis_flow_steps'])
                    vocoder_state = torch.load(vocoder_ckpt, map_location='cpu', weights_only=False)
                    vocoder = build_vocoder(arch)
                    vocoder.load_state_dict({**vocoder_state['model'], **(vocoder_state.get('ema') or {})})
                    if vocoder_state.get('quantization'):
                        bake(vocoder, vocoder_state['quantization'], 'vocoder')
                    write_wav(run / 'samples' / f'step-{step:07d}.wav', vocoder.eval()(mel.cpu())[0, 0])
            else:
                errors, buzz = [], []
                for i, sample in enumerate(evaluation[:8]):
                    mel = sample['mel'][None].float().to(device)
                    fake = model(mel)[:, 0]
                    errors.append(float(F.l1_loss(mel_spectrogram(fake), mel)))
                    buzz.append(frame_rate_buzz_db(fake))
                    if i < 2:
                        write_wav(run / 'samples' / f'step-{step:07d}-{i}.wav', fake[0])
                # eval_buzz_db: tone peaks at multiples of the frame rate; real speech is about 1-2 dB.
                result = {'eval_mel_l1': float(np.mean(errors)), 'eval_buzz_db': float(np.nanmean(buzz))}
        if lowbit is not None:
            lowbit.restore()
        if ema_decay:
            swap_ema()
        model.train()
        return result

    print(json.dumps({'stage': args.stage, 'device': str(device), 'parameters': count(model),
                      'discriminator_parameters_training_only': count(disc) if disc is not None else 0,
                      'train_clips': len(train), 'eval_clips': len(evaluation), 'start_step': step}), flush=True)
    batches = frame_batches(train, stage_cfg['batch_frames'], stage_cfg['max_batch'], args.seed + epoch) \
        if args.stage == 'acoustic' else None
    began = time.monotonic()
    last_save = began
    stop_step = step + args.steps if args.steps else total_steps
    last_log = began
    logged_from_step = step
    totals = {}
    try:
        while step < stop_step and not stopping:
            if args.minutes and time.monotonic() - began > args.minutes * 60:
                break
            timings = {}
            phase_started = time.monotonic()

            def mark(phase):
                nonlocal phase_started
                if args.profile:
                    sync(device)
                    now = time.monotonic()
                    timings[phase] = now - phase_started
                    phase_started = now

            if args.stage == 'acoustic':
                if cursor >= len(batches):
                    epoch, cursor = epoch + 1, 0
                    batches = frame_batches(train, stage_cfg['batch_frames'], stage_cfg['max_batch'], args.seed + epoch)
                items = [train[i] for i in batches[cursor]]
                cursor += 1
                batch = collate(items, device)
                mark('collate')
                if lowbit is not None and step >= lowbit_from:
                    lowbit.apply()
                loss, parts = model.losses(*batch, profile=timings if args.profile else None)
                mark('forward_including_alignment')
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                if lowbit is not None:
                    lowbit.restore()  # gradients now update the full-precision weights
                mark('backward')
                grad = torch.nn.utils.clip_grad_norm_(model.parameters(), stage_cfg['gradient_clip_norm'])
                optimizer.step()
                scheduler.step()
                mark('optimizer')
            else:
                segment = stage_cfg['segment_frames']
                mels, reals = [], []
                for item in random.sample(train, stage_cfg['batch_size']):
                    start = random.randint(0, item['mel'].shape[-1] - segment)
                    mels.append(item['mel'][:, start:start + segment].float())
                    wave = waves[item['id']][start * HOP:(start + segment) * HOP].float() / 32767
                    reals.append(wave)
                mel = torch.stack(mels).to(device)
                real = torch.stack(reals)[:, None].to(device)
                mark('collate')
                if lowbit is not None and step >= lowbit_from:
                    lowbit.apply()
                pitch = None
                if arch.get('pitch_clock'):
                    # A random clock start teaches the network to work at any phase.
                    fake, *pitch = model(mel, start=torch.rand(len(mel), 1, device=device), return_pitch=True)
                else:
                    fake = model(mel)
                adversarial_on = step >= stage_cfg['adversarial_start_step']
                parts = {}
                if adversarial_on:
                    d_loss = discriminator_loss(disc(real), disc(fake.detach()))
                    d_optimizer.zero_grad(set_to_none=True)
                    d_loss.backward()
                    torch.nn.utils.clip_grad_norm_(disc.parameters(), stage_cfg['gradient_clip_norm'])
                    d_optimizer.step()
                    parts['discriminator'] = d_loss
                    d_scheduler.step()
                mel_loss = F.l1_loss(mel_spectrogram(fake[:, 0]), mel_spectrogram(real[:, 0]))
                loss = stage_cfg['mel_loss_weight'] * mel_loss
                parts['mel'] = mel_loss
                if stage_cfg.get('stft_loss_weight', 0):
                    stft_loss = multi_resolution_stft_loss(fake[:, 0], real[:, 0])
                    loss = loss + stage_cfg['stft_loss_weight'] * stft_loss
                    parts['stft'] = stft_loss
                if pitch is not None:
                    parts['pitch'] = pitch_loss(*pitch, real[:, 0])
                    loss = loss + stage_cfg['pitch_loss_weight'] * parts['pitch']
                if adversarial_on:
                    for p in disc.parameters():
                        p.requires_grad_(False)
                    adversarial, matching = generator_losses(disc(real), disc(fake))
                    for p in disc.parameters():
                        p.requires_grad_(True)
                    loss = loss + adversarial + stage_cfg['feature_matching_weight'] * matching
                    parts.update(adversarial=adversarial, feature_matching=matching)
                mark('forward_and_discriminator')
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                if lowbit is not None:
                    lowbit.restore()  # gradients now update the full-precision weights
                mark('backward')
                grad = torch.nn.utils.clip_grad_norm_(model.parameters(), stage_cfg['gradient_clip_norm'])
                optimizer.step()
                scheduler.step()
                mark('optimizer')
            if not torch.isfinite(loss):
                raise FloatingPointError(f'Non-finite loss at step {step}')
            step += 1
            if ema_decay:
                update_ema()
            limiter()
            mark('cpu_limiter')
            if args.profile:
                print(json.dumps({'profile': 'step', 'step': step, 'seconds': timings}), flush=True)
            for key, value in {'loss': loss, **parts}.items():
                totals[key] = totals.get(key, 0.0) + float(value.detach())
            if step % args.log_every == 0:
                sync(device)
                updates = step - logged_from_step
                row = {'step': step, 'epoch': epoch, **{k: v / updates for k, v in totals.items()},
                       'grad_norm': float(grad), 'lr': scheduler.get_last_lr()[0],
                       'seconds_per_step': (time.monotonic() - last_log) / updates,
                       'mps_bytes': memory(device), **host_memory_mb()}
                last_log = time.monotonic()
                logged_from_step = step
                totals = {}
                with (run / 'metrics.jsonl').open('a') as log:
                    log.write(json.dumps(row) + '\n')
                print(json.dumps(row), flush=True)
            if not stopping and step % args.eval_every == 0:
                result = {'step': step, **evaluate()}
                # best.pt keeps the checkpoint that does best on held-out clips.
                metric = result['eval_loss' if args.stage == 'acoustic' else 'eval_mel_l1']
                if (lowbit is None or step > lowbit_from) and math.isfinite(metric) and metric < best_metric:
                    best_metric = metric
                    checkpoint(run / 'best.pt')
                    result['saved_best'] = True
                with (run / 'metrics.jsonl').open('a') as log:
                    log.write(json.dumps(result) + '\n')
                print(json.dumps(result), flush=True)
            if time.monotonic() - last_save > cfg['training']['checkpoint_every_minutes'] * 60:
                checkpoint()
                last_save = time.monotonic()
    except KeyboardInterrupt:
        print('interrupted; saving checkpoint', flush=True)
    if stopping:
        print('Stop requested; saving at the update boundary', flush=True)
    if lowbit is not None:
        lowbit.restore()
    checkpoint()
    elapsed = time.monotonic() - began
    print(json.dumps({'saved': str(ckpt_path), 'step': step, 'elapsed_minutes': elapsed / 60}), flush=True)


def optimizer_to(optimizer, device):
    for state in optimizer.state.values():
        for key, value in state.items():
            if torch.is_tensor(value):
                state[key] = value.to(device)


if __name__ == '__main__':
    main()
