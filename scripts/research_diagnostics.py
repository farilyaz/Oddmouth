"""Run matched-budget solver and vocoder frame-origin diagnostics on local checkpoints."""
import argparse
import json
from pathlib import Path
from statistics import median
import sys
from time import perf_counter

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from oddmouth.audio import FFT, HOP, frame_rate_buzz_db, mel_spectrogram  # noqa: E402
from oddmouth.data import load_acoustic, load_waves  # noqa: E402
from oddmouth.model import AcousticModel, build_vocoder  # noqa: E402
from oddmouth.text import VOCAB_SIZE  # noqa: E402
from speak import load  # noqa: E402

SOLVERS = {'euler': 1, 'midpoint': 2}
BUDGETS = (4, 8, 16)
ORIGINS = (0, 47, 101, 173)


def solver_diagnostic(model, tokens, seed):
    tokens = tokens.long()[None]
    lengths = torch.tensor([tokens.size(1)])

    def synthesize(solver, steps):
        torch.manual_seed(seed)
        return model.synthesize(tokens, lengths, steps=steps, solver=solver)[0]

    reference = synthesize('midpoint', 32)
    fine_reference = synthesize('midpoint', 64)
    fits = {}
    for budget in BUDGETS:
        for solver, cost in SOLVERS.items():
            start = perf_counter()
            mel = synthesize(solver, budget // cost)
            fits[f'{solver}_{budget}'] = {
                'log_mel_mae': (mel - reference).abs().mean().item(),
                'ms': (perf_counter() - start) * 1000,
            }
    return {
        'predicted_frames': reference.size(-1),
        'reference_log_mel_mae_64_vs_128': (reference - fine_reference).abs().mean().item(),
        'fits': fits,
    }


def hop_coherence(wave):
    """Fraction of signal energy in the mean hop-aligned cycle, excluding DC."""
    cycles = wave.reshape(-1, HOP)
    cycles = cycles - cycles.mean()
    return (cycles.mean(dim=0).square().mean() / cycles.square().mean().clamp_min(1e-12)).item()


def wave_metrics(wave):
    return {'coherent_energy_pct': 100 * hop_coherence(wave), 'buzz_db': frame_rate_buzz_db(wave)}


def grid_diagnostic(model, source, context):
    # Recompute mels at each origin, then align waveforms in source coordinates.
    span = (source.numel() - max(ORIGINS)) // HOP * HOP
    # Also exclude the analysis window's reflection padding.
    edge = context + 2
    start = (edge + 1) * HOP
    common_length = span - (2 * edge + 1) * HOP
    reconstructions = []
    for origin in ORIGINS:
        mel = mel_spectrogram(source[origin:origin + span])
        wave = model(mel)[0, 0]
        relative_start = start - origin
        reconstructions.append(wave[relative_start:relative_start + common_length])
    aligned = torch.stack(reconstructions)
    average = aligned.mean(dim=0)
    real = source[start:start + common_length]
    real_mel = mel_spectrogram(real)
    resynthesis_mels = mel_spectrogram(torch.stack((aligned[0], average)))
    mel_error = (resynthesis_mels - real_mel).abs().mean(dim=(1, 2))
    return {
        'real': wave_metrics(real),
        'native': {**wave_metrics(aligned[0]), 'log_mel_mae': mel_error[0].item()},
        'phase_average': {**wave_metrics(average), 'log_mel_mae': mel_error[1].item()},
        'origin_sensitive_energy_pct': 100 * hop_coherence(aligned[0] - average),
    }


def chunk_diagnostic(model, mel, context):
    whole = model(mel)
    frames = mel.size(-1)
    errors = {}
    for core in (32, 64, 128):
        chunks = []
        for start in range(0, frames, core):
            end = min(start + core, frames)
            left = max(start - context, 0)
            right = min(end + context, frames)
            chunk = model(mel[..., left:right])
            chunks.append(chunk[..., (start - left) * HOP:(end - left) * HOP])
        errors[str(core)] = (torch.cat(chunks, dim=-1) - whole).abs().max().item()
    return errors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=ROOT / 'data/dailytalk')
    parser.add_argument('--acoustic', type=Path, default=ROOT / 'runs/acoustic/last.pt')
    parser.add_argument('--vocoder', type=Path, default=ROOT / 'runs/vocoder/last.pt')
    parser.add_argument('--clips', type=int, default=8)
    args = parser.parse_args()
    torch.set_num_threads(1)
    splits, manifest = load_acoustic(args.data)
    waves = load_waves(args.data, manifest['shards'])
    items = [item for item in splits['eval']
             if 120 <= waves[item['id']].numel() // HOP <= 260][:args.clips]
    if args.clips < 1 or len(items) < args.clips:
        parser.error('request a positive clip count within the eligible evaluation split')
    acoustic, acoustic_step = load(args.acoustic, lambda architecture: AcousticModel(architecture, VOCAB_SIZE))
    vocoder, vocoder_step = load(args.vocoder, build_vocoder)
    context = vocoder.embed.padding[0] + sum(block.dwconv.padding[0] for block in vocoder.blocks)
    context += FFT // (2 * HOP)  # overlapping inverse STFT windows

    with torch.inference_mode():
        solver_rows = [solver_diagnostic(acoustic, item['tokens'], seed) for seed, item in enumerate(items)]
        grid_rows = [grid_diagnostic(vocoder, waves[item['id']].float() / 32767, context) for item in items]
        chunk_rows = [chunk_diagnostic(vocoder, item['mel'].float()[None], context) for item in items]

    times = torch.arange(120 * HOP, dtype=torch.float64)
    control_noise = torch.randn(times.shape, generator=torch.Generator().manual_seed(0))
    result = {
        'checkpoint_steps': {'acoustic': acoustic_step, 'vocoder': vocoder_step},
        'clip_count': len(items),
        'torch_version': torch.__version__,
        'median_predicted_frames': median(row['predicted_frames'] for row in solver_rows),
        'reference_log_mel_mae_64_vs_128': median(row['reference_log_mel_mae_64_vs_128'] for row in solver_rows),
        'solver_medians': {key: {metric: median(row['fits'][key][metric] for row in solver_rows)
                                 for metric in metrics}
                           for key, metrics in solver_rows[0]['fits'].items()},
        'grid_medians': {key: {metric: median(row[key][metric] for row in grid_rows) for metric in grid_rows[0][key]}
                         for key in ('real', 'native', 'phase_average')},
        'origin_sensitive_energy_pct': median(row['origin_sensitive_energy_pct'] for row in grid_rows),
        'chunk_context_frames_per_side': context,
        'chunk_max_abs_error': {core: max(row[core] for row in chunk_rows) for core in chunk_rows[0]},
        'coherence_controls_pct': {
            'on_grid_sine': 100 * hop_coherence(torch.sin(2 * torch.pi * 5 * times / HOP)),
            'off_grid_sine': 100 * hop_coherence(torch.sin(2 * torch.pi * 5.25 * times / HOP)),
            'white_noise': 100 * hop_coherence(control_noise),
        },
        'clips': [{'id': item['id'], 'solver': solver, 'grid': grid, 'chunks': chunk}
                  for item, solver, grid, chunk in zip(items, solver_rows, grid_rows, chunk_rows)],
    }
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
