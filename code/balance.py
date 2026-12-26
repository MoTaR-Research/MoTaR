"""Descriptive pair counts, conditional on domain and proximity in a fixed feature space."""

from __future__ import annotations
import numpy as np


def pairs(y, domain, surface, lengths, scores, width, log_length=None, keep=None):
    y, domain, surface, lengths = map(np.asarray, (y, domain, surface, lengths))
    if keep is None:
        keep = np.ones(len(y), dtype=bool)
    if (
        not all(
            x.shape == (len(y),) for x in [y, domain, surface, lengths, keep, *scores.values()]
        )
        or (lengths < 1).any()
        or keep.dtype.kind != "b"
        or not np.isin(y, [-1, 0, 1]).all()
        or not np.isfinite(surface).all()
        or not all(np.isfinite(s).all() for s in scores.values())
    ):
        raise ValueError("bad pairing input")
    take = keep & (y >= 0)
    rows = []
    for d in np.unique(domain):
        mask = (domain == d) & take
        pos, neg = np.flatnonzero(mask & (y == 1)), np.flatnonzero(mask & (y == 0))
        ok = np.ones((len(pos), len(neg)), bool)
        if width is not None:
            ok &= np.abs(surface[pos, None] - surface[neg]) <= width
        if log_length is not None:
            ok &= np.abs(np.log(lengths[pos, None]) - np.log(lengths[neg])) <= log_length
        i, j = np.nonzero(ok)
        for method, value in scores.items():
            delta = value[pos[i]] - value[neg[j]]
            rows.append(
                dict(
                    method=method,
                    domain=d,
                    possible=ok.size,
                    pairs=len(i),
                    positive=len(pos),
                    negative=len(neg),
                    pos_used=int(ok.any(axis=1).sum()),
                    neg_used=int(ok.any(axis=0).sum()),
                    above=int((delta > 0).sum()),
                    ties=int((delta == 0).sum()),
                )
            )
    for method in scores:
        x = [r for r in rows if r["method"] == method]
        totals = {k: sum(r[k] for r in x) for k in x[0] if k not in ("method", "domain")}
        rows.append(dict(method=method, domain="ALL", **totals))
    for row in rows:
        n = row["pairs"]
        row["concordance"] = (row["above"] + 0.5 * row["ties"]) / n if n else None
        row["retention"] = n / row["possible"] if row["possible"] else None
    return rows
