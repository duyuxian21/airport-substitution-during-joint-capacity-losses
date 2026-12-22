"""Service-loss criteria on a common set of recovery stages."""
import numpy as np


def importance(expected, partial, restored, weights, base):
    initial = weights @ base
    half = initial - partial @ weights
    full = initial - restored @ weights
    integrated = (2 * half + full) / 4
    bottleneck = np.minimum(half, full - half)
    return {'Partial':half,'Full':full,'Area':integrated,'Stage':bottleneck,
            'Fixed':(base - partial) @ expected}
