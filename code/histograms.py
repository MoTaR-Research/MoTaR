"""Count the test scores of the four HART drafts in fixed bins, for NTS and MoTaR. No model runs.

Writes the two files behind Figure 5, hart_histogram.csv and hart_quartiles.csv, from a trace cache.
They hold counts and quartiles only, never the score of a text. The bins are fixed: 100
bins of width 0.01 from -0.30 to 0.70, closed on the left. A score outside them is an error, so none
can be cut off. The figure was drawn after the test evaluation and is descriptive.
"""

from pathlib import Path
import argparse
import numpy as np
import pandas as pd

DRAFTS = ("H", "H-edit", "G-edit", "G")
METHODS = ("r0", "crc")
EDGES = np.arange(-30, 71) / 100                       # 100 bins, closed on the left
STORED = Path(__file__).resolve().parents[1] / "results"


def tabulate(kind, scores):
    """One row per method, draft and bin, and one row of quartiles per method and draft."""
    kind = np.asarray(kind)
    if set(kind) != set(DRAFTS):
        raise ValueError("expected the four HART drafts")
    counts, quartiles = [], []
    for method in METHODS:
        value = np.asarray(scores[method], dtype=np.float64)
        if value.shape != kind.shape or not np.isfinite(value).all():
            raise ValueError("one finite score per text required")
        if value.min() < EDGES[0] or value.max() >= EDGES[-1]:
            raise ValueError("a score lies outside the bins")
        place = np.searchsorted(EDGES, value, side="right") - 1
        for draft in DRAFTS:
            use = kind == draft
            for i, n in enumerate(np.bincount(place[use], minlength=len(EDGES) - 1)):
                counts.append((method, draft, EDGES[i], EDGES[i + 1], int(n)))
            quartiles.append((method, draft, int(use.sum()), *np.quantile(value[use], [0.25, 0.5, 0.75])))
    return (
        pd.DataFrame(counts, columns=["method", "label", "left", "right", "count"]),
        pd.DataFrame(quartiles, columns=["method", "label", "n", "q25", "median", "q75"]),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--nts", type=Path, required=True)
    p.add_argument("--cache", type=Path, required=True, help="Falcon-7B traces of section 3")
    p.add_argument("--output", type=Path, required=True, help="A new directory")
    a = p.parse_args()
    from benchmark import rows
    from diagnostics import versions
    from evaluate import combine

    records = rows(a.nts, "H_test")
    scores, _, _, context = combine(a.cache, "H_test", len(records), True)
    if context != ("falcon", False, False):
        raise ValueError("original Falcon traces required")
    a.output.mkdir(parents=True)
    for name, fresh in zip(("hart_histogram", "hart_quartiles"), tabulate(versions(records), scores)):
        fresh.to_csv(a.output / f"{name}.csv", index=False)
        stored = pd.read_csv(STORED / f"{name}.csv")
        numbers = [c for c in stored if c not in ("method", "label")]
        same = fresh[["method", "label"]].equals(stored[["method", "label"]])
        print(name, "rows agree:", same, "largest difference:", np.abs(fresh[numbers] - stored[numbers]).to_numpy().max())


if __name__ == "__main__":
    main()
