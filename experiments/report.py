"""Compare two completed runs using trailing 500-update training loss."""
import argparse
import bisect
import itertools
import json
import math
from pathlib import Path


def read(dirs):
    rows, configs = [], []
    for d in dirs:
        cfg = json.loads((d / "config.json").read_text())
        summary = json.loads((d / "summary.json").read_text())
        part = [json.loads(line) for line in (d / "train.jsonl").read_text().splitlines()]
        if cfg["smoke"] or not part or len(part) != summary["steps"]:
            raise ValueError(f"Expected complete full-scale logs in {d}")
        if rows and Path(cfg["parent"]).resolve() != (dirs[0] / "final.pt").resolve():
            raise ValueError("Second stage must descend from the supplied first stage")
        configs.append(cfg)
        rows.extend(part)
    start = rows[0]["step"]
    if any(r["step"] != i for i, r in enumerate(rows, start)) or len(rows) < 500:
        raise ValueError("Missing steps or fewer than 500 observations")
    return configs, rows


def windows(rows):
    elapsed = [ms / 3_600_000 for ms in itertools.accumulate(r["ms"] for r in rows)]
    sums = list(itertools.accumulate((r["train_loss"] for r in rows), initial=0.))
    means = [(sums[k] - sums[k - 500]) / 500 for k in range(500, len(sums))]
    return elapsed[499:], means


def compare(a, b):
    if len(a) != len(b) or any(x["step"] != y["step"] or x.get("lr") != y.get("lr")
                              for x, y in zip(a, b)):
        raise ValueError("Mismatched steps or schedule")
    if not math.isclose(a[0]["train_loss"], b[0]["train_loss"], rel_tol=1e-6):
        raise ValueError("Mismatched starting loss")
    ta, la = windows(a)
    tb, lb = windows(b)
    start = 0
    for i, (x, y) in enumerate(zip(la, lb)):
        if y >= x:
            start = i + 1
    result = dict(final_step=a[-1]["step"], muon=la[-1], yho=lb[-1],
                  yho_minus_muon=lb[-1] - la[-1], muon_hours=ta[-1], yho_hours=tb[-1],
                  yho_leads_through_end_from=a[499 + start]["step"] if start < len(la) else None)
    end = min(ta[-1], tb[-1])
    if end >= max(ta[0], tb[0]):
        i = bisect.bisect_right(ta, end) - 1
        j = bisect.bisect_right(tb, end) - 1
        result["equal_training_time"] = dict(hours=end, muon_step=a[i + 499]["step"],
                yho_step=b[j + 499]["step"], muon=la[i], yho=lb[j], yho_minus_muon=lb[j] - la[i])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arm in ("muon", "yho"):
        parser.add_argument("--" + arm, type=Path, nargs="+", required=True)
    args = parser.parse_args()
    ca, a = read(args.muon)
    cb, b = read(args.yho)
    if len(ca) != len(cb) or len(ca) > 2:
        parser.error("Supply one matched run or both stages in order")
    for x, y in zip(ca, cb):
        fields = ("project", "phase", "origin", "stage", "data_sha256", "seed", "context", "batch", "micro")
        if x["arm"] != "muon" or y["arm"] != "yho" or any(x.get(k) != y.get(k) for k in fields):
            parser.error("Mismatched configuration")
        if x["project"] == "qwen" and Path(x["parent"]).resolve() != Path(y["parent"]).resolve():
            parser.error("Different scout checkpoints")
    print(json.dumps(compare(a, b), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
