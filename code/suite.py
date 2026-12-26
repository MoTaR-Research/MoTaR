"""Locked comparators and feature windows. This file needs no labels."""

from dataclasses import replace
import numpy as np
from motar import Config, FIELDS, DELTA, score_many

PRIMARY = "crc"
BASE = ("r0", "eq7", "meanstd")
FOCUS = (PRIMARY,) + BASE
MATCHED = (
    "signed",
    "fastsame",
    "avglogp",
    "negentropy",
    "neglogrank",
    "ts",
    "lrr_mid",
    "temp07",
    "length",
    "mode_center",
    "mode_raw",
    "pit_mid",
    "signed_rms",
    "weight_nts",
    "weight_signed",
    "entropy_nts",
    "support_only",
    "nts_support",
    "signed_support",
    "hard09",
    "no_ties_mid",
)
CONTROL = {
    "no_mode": dict(head_plus=0.0, head_minus=0.0),
    "no_tail": dict(tail_scale=0.0),
    "dual_only": dict(head_plus=0.0, head_minus=0.0, tail_scale=0.0),
    "reverse": dict(clock="reversed"),
    "uniform": dict(clock="constant"),
    "information": dict(clock="information"),
    "hard": dict(temperature=0.0),
    "unscaled": dict(variance="raw"),
    "mean_sd": dict(variance="mean_sd"),
    "no_ridge": dict(ridge=0.0),
    "unit": dict(head_plus=1.0, head_minus=1.0),
    "uniform_tail": dict(entropy_power=0.0),
    "no_offset": dict(bias_scale=0.0),
    "positive": dict(choice="positive"),
    "negative": dict(choice="negative"),
    "order1": dict(order=1),
    "order4": dict(order=4),
    "order16": dict(order=16),
    "plus_quarter": dict(head_plus=0.25),
    "plus_unit": dict(head_plus=1.0),
    "minus_unit": dict(head_minus=1.0),
    "minus_three": dict(head_minus=3.0),
    "tau_half": dict(temperature=0.0625),
    "tau_twice": dict(temperature=0.25),
    "tail_half": dict(tail_scale=0.125),
    "tail_twice": dict(tail_scale=0.5),
    "ridge_half": dict(ridge=0.5),
    "ridge_twice": dict(ridge=2.0),
}
CROPS = {
    "p50": ("fraction", 0.5),
    "p75": ("fraction", 0.75),
    "p90": ("fraction", 0.9),
    "drop4": ("trim", 4),
    "drop16": ("trim", 16),
    "cap64": ("cap", 64),
    "cap128": ("cap", 128),
    "cap256": ("cap", 256),
}
CROP_KEYS = ("crc", "meanstd", "eq7")
METHODS = FOCUS + MATCHED + tuple(CONTROL)


def subset(feat, off, a, b):
    return {k: z[off[a] : off[b]] for k, z in feat.items()}, off[a : b + 1] - off[a]


def core(f, o, ref):
    d = score_many(f, o, details=True)
    out = {k: ref[k].to_numpy() for k in BASE}
    out["crc"] = d["score"]
    return out, d


def suite(f, o, ref):
    out, d = core(f, o, ref)
    n = np.diff(o)
    assert (np.diff(o) == ref.tokens.to_numpy()).all()

    def avg(z):
        return np.add.reduceat(np.array(z, dtype="d"), o[:-1]) / n

    for k in MATCHED[:6]:
        out[k] = ref[k].to_numpy()
    for k, kw in CONTROL.items():
        if k == "no_tail":
            out[k] = d["mixture"]
        else:
            out[k] = score_many(f, o, replace(Config(), **kw))
    q = f["top1"].astype(float) * f["max_tie"]
    h = (f["rank_min"] == 1).astype(float)
    r = f["z"].astype(float) - f["mu"]
    H = f["entropy"].astype(float)
    s = np.sqrt(f["var"].astype(float))
    delta = f["lowlogp"].astype(float) - f["hilogp"]
    ed = f["edelta"].astype(float)
    support = d["support"]
    out["support_only"] = support
    out["length"] = n.astype(float)
    assert np.all(out["neglogrank"] < 0)
    out["lrr_mid"] = out["avglogp"] / out["neglogrank"]
    out["temp07"] = avg(f["logp"].astype(float) - f["lowlogp"])
    out["mode_center"] = avg(h - q)
    out["mode_raw"] = avg(h)
    a = f["upper_mass"].astype(float)
    b = f["point_mass"].astype(float)
    out["pit_mid"] = avg(1 - 2 * (a + b / 2))
    out["signed_rms"] = avg(r) / np.sqrt(avg(s * s))
    w = 3 * ((np.arange(o[-1]) - np.repeat(o[:-1], n) + 0.5) / np.repeat(n, n)) ** 2
    for k, weight in [("weight_nts", w), ("entropy_nts", H**2)]:
        out[k] = (np.abs(avg(weight * delta)) - avg(weight * ed)) / (DELTA * avg(s * weight))
    out["weight_signed"] = avg(w * r) / np.sqrt(avg((w * s) ** 2))
    out["nts_support"] = out["meanstd"] + 0.25 * support
    out["signed_support"] = out["signed_rms"] + 0.25 * support
    data = H**2
    norm = avg(data)
    assert np.min(norm) > 0
    cutoff = 0.9
    value = np.divide(cutoff - a, b, out=(a < cutoff).astype(float), where=b > 0)
    ri = (np.clip(value, 0.0, 1.0) - cutoff) / np.sqrt(cutoff * (1 - cutoff))
    out["hard09"] = d["mixture"] + 0.25 * avg(data * ri) / norm
    midpoint = np.clip(a + b * 0.5, 0.0, 1.0)
    out["no_ties_mid"] = (
        d["mixture"] + 0.25 * avg(data * (1.0 - 9 * midpoint**8) * np.sqrt(17) / 8) / norm
    )
    np.testing.assert_allclose(
        out["dual_only"] + 0.25 * support, out["no_mode"], rtol=1e-10, atol=1e-10
    )
    assert set(out) == set(METHODS)
    for k, (mode, value) in CROPS.items():
        l = {
            "fraction": np.ceil(n * value),
            "cap": np.minimum(n, value),
            "trim": np.maximum(n - value, 1),
        }[mode].astype(np.int64)
        keep = (np.arange(o[-1]) - np.repeat(o[:-1], n)) < np.repeat(l, n)
        off = np.r_[0, np.cumsum(l)]
        assert keep.sum() == off[-1]
        u = score_many({a: f[a][keep] for a in FIELDS}, off)

        def av(z):
            return np.add.reduceat(z, off[:-1]) / l

        e = ed[keep]
        v = s[keep]
        num = np.abs(av(delta[keep])) - av(e)
        out[k + "_crc"] = u
        out[k + "_meanstd"] = num / (DELTA * av(v))
        out[k + "_eq7"] = num / np.sqrt(DELTA**2 * av(v**2) + av((e - np.repeat(av(e), l)) ** 2))
    return out, d
