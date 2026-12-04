# Share of households at the borrowing constraint after a transfer, from the normal CDF (not by counting nodes).
from __future__ import annotations

import numpy as np
from scipy.special import ndtr

from integration import TRUNC


def normal_interval_probability(lower, upper):
    lo, hi = np.broadcast_arrays(np.asarray(lower, float), np.asarray(upper, float))
    result = np.empty_like(hi)
    reflected = lo >= 0
    result[reflected] = ndtr(-lo[reflected]) - ndtr(-hi[reflected])
    result[~reflected] = ndtr(hi[~reflected]) - ndtr(lo[~reflected])
    return np.maximum(result, 0.0)


class ConstrainedShare:

    def __init__(self, model):
        self.model = model
        self.sd, self.mu = float(model.sd), float(model.mu)
        gap = model.x_pts[:, :, 0, None] - ((1 + model.r) * model.a + model.transfer)
        shape = gap.shape + (model.nk,)
        weight = model.D[..., None] * model.q[None, None, None, :]
        positive = weight > 0
        self.weight = weight[positive]
        self.gap = np.broadcast_to(gap[..., None], shape)[positive]
        self.base = np.broadcast_to(model.base[None, :, None, :], shape)[positive]
        self.support_mass = float(normal_interval_probability(-TRUNC, TRUNC))

    def __call__(self, delta, with_derivative=False):
        gap = self.gap - float(delta)
        positive = gap > 0
        y, base, weight = gap[positive], self.base[positive], self.weight[positive]
        v = (np.log(y / base) - self.mu) / self.sd
        probability = normal_interval_probability(-TRUNC, np.clip(v, -TRUNC, TRUNC))
        share = float(np.dot(weight, probability))
        if not with_derivative:
            return share
        interior = (v > -TRUNC) & (v < TRUNC)
        density = np.exp(-.5 * v[interior] ** 2) / (np.sqrt(2 * np.pi) * self.sd * y[interior])
        derivative = -float(np.dot(weight[interior], density))
        return share, derivative
