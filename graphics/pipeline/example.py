"""The constructed text of Figure 2, scored by the released scorer.

The probabilities are constructed, not measured. Every bar and segment of the figure is an exact
value from this file. Run it to print the values, or import `values` and `rows`.
"""
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "code"))
from motar import BETA_HIGH, BETA_LOW, DELTA, Config, rank_residual, score_many  # noqa: E402

CONTEXT, WORDS = "The", ["rain", "fell", "all", "night"]       # five input words, four scored continuations
LOGITS = np.array([
    [0.0, -0.3, -0.7, -1.1, -1.6, -2.3],
    [0.0, -1.5, -2.2, -2.8, -3.3, -4.0],
    [0.0, -0.4, -0.9, -1.3, -1.9, -2.6],
    [0.0, -0.9, -1.6, -2.3, -2.9, -3.4],
])
OBSERVED = np.array([1, 0, 4, 0])


def rows():
    """Probabilities, cumulative bounds and the tail residual of every token, one row per position."""
    p = np.exp(LOGITS)
    p /= p.sum(1, keepdims=True)
    high = np.cumsum(p, 1)
    return p, high - p, high, rank_residual(high - p, p)


def features():
    """The ten stored statistics of each scored position, as code/motar.py computes them from logits."""
    p, low, _, _ = rows()
    i = np.arange(len(LOGITS)), OBSERVED
    mu = (p * LOGITS).sum(1)
    norm = np.log(np.exp(LOGITS).sum(1))
    heat = lambda b: np.log(np.exp(b * LOGITS).sum(1))
    return dict(z=LOGITS[i], mu=mu, var=(p * (LOGITS - mu[:, None]) ** 2).sum(1), entropy=norm - mu,
                top1=np.exp(-norm), max_tie=np.ones(len(mu)), rank_min=OBSERVED + 1.0, upper_mass=low[i],
                point_mass=p[i], edelta=DELTA * mu - heat(BETA_LOW) + heat(BETA_HIGH))


def values():
    """Per-token bars and document values, by the equations, checked against the released scorer."""
    f, c = features(), Config()
    n = len(LOGITS)
    q, r = f["top1"], f["z"] - f["mu"]
    h = (OBSERVED == 0) - q
    t = (np.arange(n) + 0.5) / n
    b = -f["mu"] / (1 - q) / (1 + f["entropy"])
    modal = {s: 3 * t**2 * lam * b * h for s, lam in ((1, c.head_plus), (-1, c.head_minus))}
    offset = 2 * f["edelta"].mean() / DELTA
    branch, own = {}, {}
    for s, lam in ((1, c.head_plus), (-1, c.head_minus)):
        g = 3 * t**2 * lam * b
        scale = np.sqrt((f["var"] + g**2 * q * (1 - q) + 2 * s * g * q * f["mu"]).mean())
        own[s] = scale
        branch[s] = ((s * r - modal[s]).mean() - (offset if s < 0 else 0)) / scale
    tau = c.temperature
    soft = tau * np.log((np.exp(branch[1] / tau) + np.exp(branch[-1] / tau)) / 2)
    tail, weight = rank_residual(f["upper_mass"], f["point_mass"]), f["entropy"] ** 2
    score = soft + c.tail_scale * (weight * tail).sum() / weight.sum()
    d = score_many(f, [0, n], details=True)
    for mine, theirs in ((branch[1], "positive"), (branch[-1], "negative"), (soft, "mixture"), (offset, "offset"), (score, "score")):
        assert np.isclose(mine, d[theirs][0], rtol=0, atol=1e-8), theirs
    return dict(r=r, half=modal[1], double=modal[-1], tail=tail, weight=weight, entropy=f["entropy"], offset=offset,
                forward=branch[1], reflected=branch[-1], scale_forward=own[1], scale_reflected=own[-1], soft=soft, score=score)


if __name__ == "__main__":
    np.set_printoptions(precision=3, suppress=True)
    print(rows()[0])
    for key, value in values().items():
        print(f"{key:9}", np.asarray(value))
