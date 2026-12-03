"""Test how clock-bin phases change when the vocoder's frame origin moves."""
import argparse
import json
from pathlib import Path
from statistics import median

import torch
import torch.nn.functional as F

from research_diagnostics import ROOT, wave_metrics
from oddmouth.audio import FFT, HOP, mel_spectrogram
from oddmouth.data import load_acoustic, load_waves
from oddmouth.model import build_vocoder
from speak import load

ORIGINS = (0, 23, 47, 78, 101, 137, 173, 219)


def phase_design():
    harmonic = torch.arange(4, 60, dtype=torch.float64)
    origin = torch.tensor(ORIGINS, dtype=torch.float64)
    grid_basis = torch.exp(-2j * torch.pi * harmonic[:, None] * origin / HOP)
    # On a seven-origin training fold, exclude highly collinear harmonic bases.
    max_correlation = ((grid_basis.sum(dim=1, keepdim=True) - grid_basis) / (len(ORIGINS) - 1)).abs().amax(dim=1)
    keep = max_correlation <= 0.75
    basis = grid_basis[keep]
    return harmonic[keep].long(), torch.stack((torch.ones_like(basis), basis), dim=-1)


def clock_spectrum(waves, harmonics):
    cycles = waves.double().reshape(len(ORIGINS), -1, HOP)
    return torch.fft.rfft(cycles.mean(dim=1))[:, harmonics].T


def phase_errors(spectrum, basis):
    """Normalized held-out complex error for source, grid and joint phase models."""
    errors = {}
    for label, design in (('source', basis[..., :1]), ('grid', basis[..., 1:]), ('joint', basis)):
        predicted = torch.empty_like(spectrum)
        for omitted in range(len(ORIGINS)):
            keep = torch.arange(len(ORIGINS)) != omitted
            fit = torch.linalg.lstsq(design[:, keep], spectrum[:, keep, None], driver='gels').solution
            predicted[:, omitted] = (design[:, omitted, None] @ fit).flatten()
        total = spectrum.abs().square().sum().clamp_min(1e-20)
        errors[label] = ((predicted - spectrum).abs().square().sum() / total).item()
    return errors


def template_trials(signals, harmonics):
    """Learn one additive clock cycle from other clips, then test it at origin zero."""
    templates = []
    for _, _, grid in signals:
        full_spectrum = torch.zeros(HOP // 2 + 1, dtype=grid.dtype)
        full_spectrum[harmonics] = grid
        templates.append(torch.fft.irfft(full_spectrum, n=HOP).float())
    total_template = torch.stack(templates).sum(dim=0)
    for (native, source, _), template in zip(signals, templates):
        correction = (total_template - template) / (len(signals) - 1)
        corrected = (native.reshape(-1, HOP) - correction).flatten()
        real_mel = mel_spectrogram(source)
        errors = (mel_spectrogram(torch.stack((native, corrected))) - real_mel).abs().mean(dim=(1, 2))
        yield {label: {**wave_metrics(signal), 'log_mel_mae': error.item()}
               for label, signal, error in zip(('native', 'corrected'), (native, corrected), errors)}


def variants(model, source, context):
    span = (source.numel() - max(ORIGINS)) // HOP * HOP
    start = (context + 3) * HOP
    length = span - (2 * context + 5) * HOP
    pad = (FFT - HOP) // 2
    window = torch.hann_window(FFT)
    neural, exact = [], []
    for origin in ORIGINS:
        signal = source[origin:origin + span]
        reconstructed = model(mel_spectrogram(signal))[0, 0]
        padded = F.pad(signal[None, None], (pad, pad), mode='reflect')[0]
        spec = torch.stft(padded, FFT, HOP, window=window, center=False, return_complex=True)
        inverted = model.istft(spec.real, spec.imag)[0, 0]
        region = slice(start - origin, start - origin + length)
        neural.append(reconstructed[region])
        exact.append(inverted[region])
    return torch.stack(neural), torch.stack(exact), source[start:start + length]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=ROOT / 'data/dailytalk')
    parser.add_argument('--vocoder', type=Path, default=ROOT / 'runs/vocoder/last.pt')
    parser.add_argument('--clips', type=int, default=8)
    args = parser.parse_args()
    torch.set_num_threads(1)
    splits, manifest = load_acoustic(args.data)
    waves = load_waves(args.data, manifest['shards'])
    model, step = load(args.vocoder, build_vocoder)
    context = model.embed.padding[0] + sum(block.dwconv.padding[0] for block in model.blocks) + FFT // (2 * HOP)
    min_frames = max(120, 2 * context + 7)
    items = [item for item in splits['eval']
             if min_frames <= waves[item['id']].numel() // HOP <= 260][:args.clips]
    if args.clips < 2 or len(items) != args.clips:
        parser.error('request at least two clips within the eligible evaluation split')

    harmonics, basis = phase_design()
    samples = torch.arange(80 * HOP, dtype=torch.float64)[None]
    offset = torch.tensor(ORIGINS, dtype=torch.float64)[:, None]
    rate = 2 * torch.pi * harmonics[0].item() / HOP
    fixed = torch.sin(rate * samples).expand(len(ORIGINS), -1)
    grid = torch.sin(rate * (samples - offset) + 0.2)
    controls = {kind: phase_errors(clock_spectrum(signal, harmonics), basis)
                for kind, signal in (('source_tone', fixed), ('grid_tone', grid), ('mixed_tone', fixed + grid))}

    clips, signals = [], []
    with torch.inference_mode():
        for item in items:
            neural, exact, source = variants(model, waves[item['id']].float() / 32767, context)
            spectrum = clock_spectrum(neural, harmonics)
            grid_fit = torch.linalg.lstsq(basis, spectrum[..., None], driver='gels').solution[:, 1, 0]
            signals.append((neural[0], source, grid_fit))
            clips.append({
                'id': item['id'],
                'neural': phase_errors(spectrum, basis),
                'exact': phase_errors(clock_spectrum(exact, harmonics), basis),
                'exact_waveform_max_error': (exact - source).abs().max().item(),
            })
        for clip, trial in zip(clips, template_trials(signals, harmonics)):
            clip['template'] = trial
    result = {
        'vocoder_step': step,
        'origins_samples': ORIGINS,
        'analyzed_harmonics': harmonics.tolist(),
        'controls': controls,
        'median_errors': {kind: {fit: median(clip[kind][fit] for clip in clips)
                                 for fit in ('source', 'grid', 'joint')} for kind in ('neural', 'exact')},
        'template_medians': {
            kind: {metric: median(clip['template'][kind][metric] for clip in clips)
                   for metric in clips[0]['template'][kind]} for kind in ('native', 'corrected')
        },
        'exact_waveform_max_error': max(clip['exact_waveform_max_error'] for clip in clips),
        'clips': clips,
    }
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
