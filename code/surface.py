"""Controlled input transformations and a supervised diagnostic based on visible form."""

import re
import unicodedata
import numpy as np


def flatten(text):
    s = unicodedata.normalize("NFKC", text)
    s = re.sub("[\u200b\u200c\u200d\ufeff]", "", s)
    v = " ".join(s.split())
    if not v:
        raise ValueError("empty after normalization")
    return v


NAMES = (
    "log_chars",
    "log_words",
    "space",
    "newline",
    "repeated_space",
    "format",
    "nonascii",
    "digit",
    "upper",
    "punct",
    "tab",
    "edge_space",
    "double_line",
    "terminal_stop",
    "max_word",
)


def form_features(text):
    n = len(text)
    tokens = text.split()
    if not tokens:
        raise ValueError("empty generation")
    vals = [
        np.log1p(n),
        np.log1p(len(tokens)),
        text.count(" ") / n,
        text.count("\n") / n,
        len(re.findall(r"\s{2,}", text)) / n,
        sum(unicodedata.category(c) == "Cf" for c in text) / n,
        sum(not c.isascii() for c in text) / n,
        sum(c.isdigit() for c in text) / n,
        sum(c.isupper() for c in text) / n,
        sum(unicodedata.category(c).startswith("P") for c in text) / n,
        text.count("\t") / n,
        int(text.strip() != text),
        text.count("\n\n") / n,
        int(text.rstrip()[-1] in ".?!。？！"),
        np.log1p(max(map(len, tokens))),
    ]
    if len(vals) != len(NAMES) or not np.isfinite(vals).all():
        raise ValueError("bad feature")
    return np.asarray(vals, dtype=np.float64)


def model():
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import LogisticRegression

    return make_pipeline(
        StandardScaler(), LogisticRegression(C=1.0, solver="lbfgs", max_iter=2000, tol=1.0e-8)
    )
