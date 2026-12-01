"""Low-bit weights for oddsexyboi, the 3-bit Oddmouth model.

Training keeps a full-precision copy of every weight. During each forward and
backward pass the weight matrices are swapped for their low-bit versions, and
the gradient then updates the full-precision copy (a straight-through
estimator). The finished model is the low-bit weights, so it downloads small.

Each weight matrix is split into groups of `group` consecutive values. A group
stores `bits`-bit codes plus a 16-bit scale and offset (uniform levels between
the group's minimum and maximum). Layers whose names contain one of `keep`
(the model's input and output layers, which measured as the most sensitive)
use `keep_bits` instead. Biases, norms and small tensors stay in 16-bit.
"""
import torch
import torch.nn.functional as F

MIN_SIZE = 1024  # tensors smaller than this stay 16-bit


def quantize(weight, bits, group):
    """Low-bit version of a weight tensor, returned in its original dtype and shape."""
    flat = weight.detach().reshape(-1).float()
    pad = (-flat.numel()) % group
    groups = F.pad(flat, (0, pad)).reshape(-1, group)
    low, high = groups.min(1, keepdim=True).values, groups.max(1, keepdim=True).values
    # Scale and offset are stored as fp16, so round them the same way here.
    scale = ((high - low) / (2 ** bits - 1)).clamp_min(2 ** -24).half().float()
    low = low.half().float()
    codes = ((groups - low) / scale).round().clamp(0, 2 ** bits - 1)
    return (codes * scale + low).reshape(-1)[:flat.numel()].reshape(weight.shape).to(weight.dtype)


def targets(model, settings, stage):
    """(name, parameter, bits) for every weight that is stored low-bit."""
    keep = settings.get('keep', {}).get(stage, [])
    for name, param in model.named_parameters():
        if param.dim() >= 2 and param.numel() >= MIN_SIZE:
            bits = settings['keep_bits'] if any(k in name for k in keep) else settings['bits']
            yield name, param, bits


class LowBitWeights:
    """Swap a model's weights for their low-bit versions, and back again."""

    def __init__(self, model, settings, stage):
        self.params = [(p, bits) for _, p, bits in targets(model, settings, stage)]
        self.group = settings['group']
        self.saved = None

    def apply(self):
        if self.saved is not None:
            return
        self.saved = [p.data for p, _ in self.params]
        for p, bits in self.params:
            p.data = quantize(p.data, bits, self.group)

    def restore(self):
        if self.saved is None:
            return
        for (p, _), data in zip(self.params, self.saved):
            p.data = data
        self.saved = None


def bake(model, settings, stage):
    """Replace a model's weights with their low-bit versions for good (listening and export)."""
    with torch.no_grad():
        for _, p, bits in targets(model, settings, stage):
            p.copy_(quantize(p, bits, settings['group']))
    return model


def stored_bytes(model, settings, stage):
    """Size of the packed model: low-bit codes, fp16 scales and offsets, and fp16 for the rest."""
    low = {id(p): bits for _, p, bits in targets(model, settings, stage)}
    total = 0.0
    for p in model.parameters():
        if id(p) in low:
            total += p.numel() * low[id(p)] / 8 + -(-p.numel() // settings['group']) * 4
        else:
            total += p.numel() * 2
    return int(total)
