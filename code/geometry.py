"""Exact calculations for a conditional residual curve, intended for checks on small alphabets."""

import numpy as np


def interval_blocks(logits):
    z = np.asarray(logits, dtype="d")
    if z.ndim != 1 or z.size < 2 or not np.isfinite(z).all():
        raise ValueError("nonempty finite logit vector required")
    z = z - z.max()
    p = np.exp(z)
    p /= p.sum()
    if np.any(p == 0):
        raise ArithmeticError("underflow in verification example")
    levels = np.unique(z)[::-1]
    group = np.searchsorted(-levels, -z)
    mass = np.bincount(group, weights=p)
    right = mass.cumsum()
    left = np.r_[0.0, right[:-1]]
    return z, p, levels, right, left[group], right[group]


def curve(z, u):
    _, _, _, _, lo, hi = interval_blocks(z)
    u = np.atleast_1d(u).astype(float)
    if not np.all((0 <= u) & (u <= 1)):
        raise ValueError("invalid CDF argument")
    return np.clip((u[None, :] - lo[:, None]) / (hi - lo)[:, None], 0.0, 1.0) - u[None, :]
