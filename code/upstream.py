"""Post hoc audit with original RAID source IDs. Operates entirely on local data."""

from pathlib import Path
import argparse
import csv
import hashlib
import pandas as pd
from benchmark import SPLITS, TASKS, rows, partition, target, clean
from evaluate import combine
from source_analysis import audit
from replay_check import match

ROOT = Path(__file__).resolve().parents[1]
TRAIN_SHA = "52f04ceebc126064e68fbd22d8b736964065745464f4bfd52e488150b49f84e4"


def upstream_index(training, release):
    with training.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != TRAIN_SHA:
            raise ValueError("RAID archive does not match the recorded release")
    expected = {}
    for tag in ["R_dev", "R_test"]:
        for i, row in enumerate(release[tag]):
            uid = row["id"].removeprefix(row["domain"] + "-")
            if uid in expected:
                raise ValueError("duplicate original identifier")
            expected[uid] = (tag, i, row)
    if len(expected) != 8000:
        raise ValueError("wrong starting population")
    seen = set()
    found = []
    csv.field_size_limit(16 * 2**20)
    with training.open(encoding="utf-8", newline="") as f:
        header = next(csv.reader(f))
        assert header == [
            "id",
            "adv_source_id",
            "source_id",
            "model",
            "decoding",
            "repetition_penalty",
            "attack",
            "domain",
            "title",
            "prompt",
            "generation",
        ]
        for row in csv.reader(f, strict=True):
            if len(row) != len(header):
                raise ValueError("malformed CSV row")
            if row[0] not in expected:
                continue
            uid, parent, source, model, _, _, attack, domain, title, _, text = row
            if uid in seen or not source:
                raise ValueError("unresolved source identifier")
            seen.add(uid)
            tag, i, item = expected[uid]
            found.append(
                dict(
                    split=tag,
                    row=i,
                    key=uid,
                    source=source,
                    parent=parent,
                    domain=domain,
                    match_text=text.strip() == item["generation"].strip(),
                    match_title=clean(title) == clean(item.get("title")),
                    match_domain=domain == item["domain"],
                    match_label=(model != "human") == item["task_level2"],
                    match_attack="attack(" + attack + ")" == item["note"].split(",")[0],
                )
            )
    if seen != set(expected):
        raise ValueError("missing comparison records")
    q = pd.DataFrame(found)
    if not q.filter(like="match_").all().all():
        raise ValueError("content differs across releases")
    return q


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ["nts", "cache", "train", "output"]:
        parser.add_argument("--" + k, required=True, type=Path)
    a = parser.parse_args()
    a.output.mkdir(parents=True, exist_ok=False)
    raw = {k: rows(a.nts, k) for k in SPLITS}
    source = upstream_index(a.train, raw)
    print("verified mapping and labels", len(source), flush=True)
    score = {}
    enc = {}
    y = {}
    for k in SPLITS:
        x, _, enc[k], context = combine(a.cache, k, len(raw[k]), False)
        if context != ("falcon", False, False):
            raise ValueError("expected original unmodified Falcon traces")
        score[k] = x[["r0", "crc"]]
        y[k] = {t: target(t, raw[k]) for t in TASKS if t[0] == k[0]}
    frames = partition(a.nts, enc)
    stats, table, interval = audit(frames, y, score, source, ["r0"], "crc")
    for tag, values, ids in [
        ("upstream_groups", stats, "grouping split"),
        ("upstream_scores", table, "grouping policy task method domain"),
        ("upstream_intervals", interval, "grouping policy task statistic reference"),
    ]:
        values.to_csv(a.output / (tag + ".csv"), index=False)
        prior = pd.read_csv(
            ROOT / "results" / (tag + ".csv"), float_precision="round_trip"
        )
        match(tag, prior, values, ids)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("run without -O")
    main()
