"""Offline extraction for fixed, single-document scoring. This program never fits a threshold."""

from __future__ import annotations
import argparse
import json
from pathlib import Path
import os
import sys
import time

import numpy as np
import torch

from benchmark import SPLITS, rows
from detectors import encode, source_nts, stable_nts
from motar import FIELDS, DELTA
from surface import flatten

KEYS = FIELDS + ("lowlogp", "hilogp", "logp", "ties")
NAMES = (
    "r0",
    "meanstd",
    "eq7",
    "signed",
    "fastsame",
    "avglogp",
    "negentropy",
    "neglogrank",
    "ts",
)
BLOCK = 64
DS = SPLITS + ("E_all", "X_ar", "X_es", "X_fr", "X_zh")


@torch.inference_mode()
def summarize(logits, targets, block=80):
    """All vocabulary reductions are in fp32 after a BF16 forward. Maximum-shifted logits."""
    parts = []
    if logits.ndim != 2 or targets.shape != (len(logits),) or not len(logits):
        raise ValueError("expected an aligned nonempty sequence")
    for raw, y in zip(logits.split(block), targets.split(block)):
        z = raw.float()
        z = z - z.amax(1, keepdim=True)
        p = z.softmax(1)
        mu = (p * z).sum(1)
        v = (p * (z - mu[:, None]).square()).sum(1)
        obs = z.gather(1, y[:, None]).squeeze(1)
        normalizer = torch.logsumexp(z, 1)
        lo = torch.logsumexp(z / 0.7, 1)
        hi = torch.logsumexp(z / 1.4, 1)
        more = z > obs[:, None]
        tied = z == obs[:, None]
        row = dict(
            z=obs,
            mu=mu,
            var=v,
            entropy=normalizer - mu,
            top1=(-normalizer).exp(),
            max_tie=z.eq(0).sum(1),
            rank_min=1 + more.sum(1),
            upper_mass=(p * more).sum(1),
            point_mass=(p * tied).sum(1),
            edelta=DELTA * mu - lo + hi,
            lowlogp=obs / 0.7 - lo,
            hilogp=obs / 1.4 - hi,
            logp=obs - normalizer,
            ties=tied.sum(1),
        )
        parts.append(torch.stack([row[k] for k in KEYS], dim=1))
    a = torch.cat(parts).cpu().numpy()
    if not np.isfinite(a).all():
        raise FloatingPointError("nonfinite trace")
    return a


def controls(a, legacy):
    """Historical arithmetic and two stable readings use identical document support."""
    f = dict(zip(KEYS, a.astype(np.float64).T))
    e = f["edelta"]
    m = e.mean()
    gap = (f["lowlogp"] - f["hilogp"]).mean()
    v = f["var"]
    first = DELTA * np.sqrt(v).mean()
    second = np.sqrt(DELTA**2 * v.mean() + np.mean((e - m) ** 2))
    if not 0 < first <= second + 1.0e-10:
        raise ArithmeticError("missing conditional variation")
    r = f["z"] - f["mu"]
    mid = f["rank_min"] + 0.5 * (f["ties"] - 1)
    q = dict(
        r0=legacy,
        meanstd=(abs(gap) - m) / first,
        eq7=(abs(gap) - m) / second,
        signed=(gap - m) / first,
        fastsame=r.sum() / np.sqrt(v.sum()),
        avglogp=f["logp"].mean(),
        negentropy=-f["entropy"].mean(),
        neglogrank=-np.log(mid).mean(),
        ts=abs(gap),
    )
    return np.array([q[k] for k in NAMES])


def part_path(cache, split, start):
    return Path(cache) / split / f"{start:05d}.npz"


def store(path, offset, ids, stats, base, extra, metadata, start):
    if path.exists():
        raise FileExistsError(path)
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    with tmp.open("xb") as f:
        np.savez(
            f,
            offset=offset,
            ids=ids,
            features=stats,
            base=base,
            extra=extra,
            metadata=json.dumps(metadata, sort_keys=True),
            start=start,
            fields=np.array(KEYS),
            names=np.array(NAMES),
        )
    os.link(tmp, path)
    tmp.unlink()


@torch.inference_mode()
def shard(model, tk, items, normalized=False, stable_scale=False):
    dev = model.get_input_embeddings().weight.device
    observations = []
    base = []
    ids = []
    extras = []
    for row in items:
        text = row["generation"]
        tok = encode(tk, flatten(text) if normalized else text).to(dev)
        x = tok.unsqueeze(0)
        logits = model(input_ids=x, attention_mask=torch.ones_like(x)).logits[0, :-1]
        legacy = source_nts(logits, tok[1:])
        a = summarize(logits, tok[1:])
        b = controls(a, legacy)
        # The precision comparison uses the algebraic gap from centred logits.
        # The surface experiment reused each unmodified trace when the IDs matched.
        # These choices affect only the two floating-point scale diagnostics.
        changed = normalized and not torch.equal(tok.cpu(), encode(tk, text))
        if stable_scale or changed:
            aux = stable_nts(dict(zip(KEYS, a.T)))
            for key, value in aux.items():
                b[NAMES.index(key)] = value
        vals = []
        if not np.isfinite(b).all() or not np.isfinite(vals).all():
            raise FloatingPointError(f"nonfinite detector at position {len(ids)} in shard")
        observations.append(a)
        base.append(b)
        ids.append(tok.cpu().numpy().astype(np.int32))
        extras.append(vals)
        del logits
    return (
        np.cumsum([0] + list(map(len, ids))),
        np.concatenate(ids),
        np.concatenate(observations),
        np.stack(base),
        np.asarray(extras),
    )


def args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--nts", required=True, type=Path, help="Pinned local author repository")
    p.add_argument("--model", required=True, type=Path, help="Verified local model snapshot")
    p.add_argument("--proxy", choices=["falcon", "q05"], default="falcon")
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--split", nargs="+", choices=DS, default=list(SPLITS))
    p.add_argument("--stable-scale", action="store_true")
    p.add_argument("--normalized", action="store_true")
    p.add_argument("--worker", type=int, default=0)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--resume", action="store_true")
    p.add_argument(
        "--allow-verified-falcon-code",
        action="store_true",
        help="Use the local legacy Falcon implementation after independently verifying the snapshot",
    )
    return p.parse_args()


def main():
    from transformers import AutoModelForCausalLM, AutoTokenizer

    a = args()
    if not 0 <= a.worker < a.workers:
        raise ValueError("worker must be in [0,workers)")
    if not a.model.is_dir() or not (a.nts / "TeSeN" / "detector.py").is_file():
        raise FileNotFoundError("model snapshot or NTS repository not found")
    if a.proxy == "falcon" and not a.allow_verified_falcon_code:
        raise ValueError(
            "The main comparison uses the verified local Falcon code, see REPRODUCIBILITY.md"
        )
    sys.path.append(str(a.nts.resolve()))
    tk = AutoTokenizer.from_pretrained(
        str(a.model), local_files_only=True, trust_remote_code=False
    )
    m, load = AutoModelForCausalLM.from_pretrained(
        str(a.model),
        local_files_only=True,
        output_loading_info=True,
        torch_dtype=torch.bfloat16,
        use_safetensors=True,
        trust_remote_code=a.proxy == "falcon",
    )
    if any(
        load.get(x) for x in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")
    ):
        raise RuntimeError(load)
    if a.proxy == "falcon" and (
        "transformers_modules." not in type(m).__module__ or m.config.vocab_size != 65024
    ):
        raise ValueError("unexpected Falcon class or vocabulary")
    if a.proxy == "q05" and type(m).__name__ != "Qwen2ForCausalLM":
        raise ValueError("expected Qwen2.5-0.5B")
    m = m.requires_grad_(False).eval().to("cuda")
    if any(x.training for x in m.modules()):
        raise RuntimeError("model outside eval mode")
    for split in a.split:
        data = rows(a.nts, split)
        for index, i in enumerate(range(0, len(data), BLOCK)):
            if index % a.workers != a.worker:
                continue
            path = part_path(a.output, split, i)
            meta = dict(
                proxy=a.proxy,
                normalized=a.normalized,
                stable_scale=a.stable_scale,
                split=split,
                count=min(len(data) - i, BLOCK),
            )
            if path.exists() and a.resume:
                with np.load(path, allow_pickle=False) as f:
                    if (
                        json.loads(str(f["metadata"])) != meta
                        or int(f["start"]) != i
                        or list(f["names"]) != list(NAMES)
                        or list(f["fields"]) != list(KEYS)
                        or len(f["base"]) != meta["count"]
                        or not np.isfinite(f["features"]).all()
                    ):
                        raise ValueError(f"incompatible cached record {path}")
                continue
            tic = time.perf_counter()
            trace = shard(m, tk, data[i : i + BLOCK], normalized=a.normalized, stable_scale=a.stable_scale)
            store(path, *trace, meta, i)
            print(split, i, len(trace[3]), round(time.perf_counter() - tic, 3), flush=True)


if __name__ == "__main__":
    main()
