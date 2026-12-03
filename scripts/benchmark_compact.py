"""Compare untrained model structure and ONNX CPU kernels with matched inputs."""
import gzip
import json
from pathlib import Path
import statistics
import sys
import tempfile
import time

import onnxruntime as ort
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from oddmouth.model import AcousticModel, build_vocoder, count
from oddmouth.quant import bake, stored_bytes
from oddmouth.text import VOCAB_SIZE
from scripts.export_browser import ExportAttention, FlowStep, TextEncoder, export, vocoder_axes, vocoder_inputs


def time_session(path, inputs):
    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    session = ort.InferenceSession(str(path), sess_options=options, providers=['CPUExecutionProvider'])
    for _ in range(3):
        session.run(None, inputs)
    times = []
    for _ in range(10):
        start = time.perf_counter()
        session.run(None, inputs)
        times.append((time.perf_counter() - start) * 1000)
    return round(statistics.median(times), 2)


@torch.inference_mode()
def measure(name, folder):
    torch.manual_seed(17)
    config = json.loads((ROOT / 'configs' / f'{name}.json').read_text())
    arch, quant = config['architecture'], config['quantization']
    acoustic = AcousticModel(arch, VOCAB_SIZE).eval()
    vocoder = build_vocoder(arch).eval()
    packed = stored_bytes(acoustic, quant, 'acoustic') + stored_bytes(vocoder, quant, 'vocoder')
    bake(acoustic, quant, 'acoustic')
    bake(vocoder, quant, 'vocoder')
    for block in (*acoustic.encoder, *acoustic.decoder):
        block.attn = ExportAttention(block.attn)
    encoder = TextEncoder(acoustic)
    decoder = FlowStep(acoustic)

    def flow_args(frames):
        return (torch.randn(1, frames, 80), torch.randn(1, frames, 80),
                torch.randn(1, frames, acoustic.decoder_width), torch.tensor([.5]))

    token_args = tuple((torch.randint(3, VOCAB_SIZE, (1, n)),) for n in (17, 41))
    mel_args = tuple(vocoder_inputs(vocoder, torch.randn(1, n, 80)) for n in (27, 48))
    flow_in = ['noise', 'prior', 'condition', 'time']
    text_out = ['duration', 'prior', 'condition']
    jobs = [
        ('text', encoder, *token_args, ['tokens'], text_out,
         {n: {1: 'tokens'} for n in ['tokens', *text_out]}),
        ('flow', decoder, flow_args(27), flow_args(48), flow_in, ['velocity'],
         {n: {1: 'frames'} for n in ('noise', 'prior', 'condition', 'velocity')}),
        ('vocoder', vocoder, *mel_args, *vocoder_axes(vocoder)),
    ]
    sizes, speed = {}, {}
    for graph, module, args, check, ins, outs, axes in jobs:
        path = folder / f'{graph}.onnx'
        export(module, args, check, path, ins, outs, axes)
        raw = path.read_bytes()
        sizes[graph] = {'onnx': len(raw), 'gzip': len(gzip.compress(raw, compresslevel=9, mtime=0))}
        if graph != 'text':
            trial = flow_args(344) if graph == 'flow' else vocoder_inputs(vocoder, torch.randn(1, 344, 80))
            speed[graph] = time_session(path, dict(zip(ins, (t.numpy() for t in trial))))
    return {'parameters': count(acoustic) + count(vocoder), 'packed_weight_estimate': packed,
            'graph_bytes': sizes, 'milliseconds_at_344_frames': speed}


if __name__ == '__main__':
    torch.set_num_threads(1)
    torch.backends.mha.set_fastpath_enabled(False)
    with tempfile.TemporaryDirectory() as tmp:
        for name in ('oddsexyboi', 'oddcompact'):
            print(json.dumps({'model': name, **measure(name, Path(tmp))}), flush=True)
