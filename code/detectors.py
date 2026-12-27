"""A shared single-document interface. Models and source dependencies stay outside the package."""

from __future__ import annotations
import math
import numpy as np
import torch

from motar import DELTA, from_logits, score_many


def stable_nts(features):
    """Recover both scales using the affine gap identity on stored float32 features."""
    z, mu, v, e = (features[k].astype(np.float64) for k in ("z", "mu", "var", "edelta"))
    gap = DELTA * np.mean(z - mu) + e.mean()
    num = abs(gap) - e.mean()
    a = DELTA * np.sqrt(v).mean()
    b = np.sqrt(DELTA**2 * v.mean() + e.var())
    if not 0 < a <= b + 1.0e-10:
        raise ArithmeticError("degenerate reference scale")
    return dict(meanstd=num / a, eq7=num / b)


@torch.inference_mode()
def source_nts(logits, labels):
    """Original, unrevised NTS function on the same causal logits."""
    from TeSeN.detector import TeSeN

    det = TeSeN.__new__(TeSeN)
    mask = torch.ones((1, len(labels)), dtype=torch.float16, device=logits.device)
    return float(
        det.Temperature_Sensitivity_sample(
            logits.unsqueeze(0), labels.unsqueeze(0), mask, T1=0.7, T2=1.4
        )
    )


def encode(tokenizer, text):
    if not isinstance(text, str) or not text.strip():
        raise ValueError("nonempty text required")
    enc = tokenizer(
        text,
        return_tensors="pt",
        return_token_type_ids=False,
        return_attention_mask=True,
        truncation=True,
        max_length=512,
    )
    ids = enc.input_ids
    if ids.ndim != 2 or ids.shape[0] != 1 or not (2 <= ids.size(-1) <= 512):
        raise ValueError("text must give 2 to 512 token IDs after truncation")
    if not enc.attention_mask.bool().all():
        raise ValueError("padding is unsupported")
    return ids[0]


@torch.inference_mode()
def score_one(model, ids, *, legacy=True, check=False):
    """Return one fixed scalar per detector. Do not provide labels or batch statistics."""
    if model.training or ids.dtype != torch.long or ids.ndim != 1 or not 2 <= len(ids) <= 512:
        raise ValueError("expected an eval-mode model and unpadded next-token inputs")
    ids = ids.to(model.get_input_embeddings().weight.device)
    tensor = ids[None, :]
    logits = model(input_ids=tensor, attention_mask=torch.ones_like(tensor)).logits[0, :-1, :]
    if logits.ndim != 2 or logits.shape[0] + 1 != ids.numel():
        raise RuntimeError("next-token alignment failed")
    feat = from_logits(logits, ids[1:], block=80)
    crc = float(score_many(feat, [0, len(ids) - 1])[0])
    out = {"crc": crc, **stable_nts(feat)}
    if legacy:
        out["r0"] = source_nts(logits, ids[1:])
    if not np.all(np.isfinite(list(out.values()))):
        raise FloatingPointError("nonfinite score")
    return out
