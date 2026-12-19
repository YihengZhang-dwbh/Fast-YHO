"""Offline end-to-end checks on small models with the real update paths."""
import argparse
import json
import tempfile
from pathlib import Path

import numpy as np
import torch

from .decoder import rate
from .prepare import pack, split_indices, verify
from .report import compare
from .run import main


def check(device):
    indices = split_indices()
    val, train = indices["val"], indices["train"]
    np.testing.assert_array_equal(np.sort(np.concatenate([val, train])), np.arange(100000))
    np.testing.assert_array_equal(val[[0, -1]], [64992, 82032])
    np.testing.assert_array_equal(train[[0, -1]], [10950, 31310])
    if len(val) != 50 or len(train) != 99950:
        raise RuntimeError("Unexpected document split")
    ids = pack([[97, 98], [99], [100, 101]], [2, 0])
    np.testing.assert_array_equal(ids, [100, 101, 97, 98])
    try:
        verify(np.zeros(94329, dtype=np.int32), "val")
    except ValueError as exc:
        if "SHA256" not in str(exc):
            raise
    else:
        raise RuntimeError("Incorrect token content passed verification")
    a = [dict(step=k, train_loss=2., ms=1.) for k in range(1, 1001)]
    b = [dict(step=k, train_loss=2. if k <= 500 else 1., ms=2.) for k in range(1, 1001)]
    result = compare(a, b)
    if (result["yho_leads_through_end_from"] != 501 or result["yho_minus_muon"] != -1.
            or result["equal_training_time"]["yho_step"] != 500):
        raise RuntimeError("Window or time alignment failed")
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)

        def train(name, *argv):
            path = root / name
            main([*argv, "--device", device, "--smoke", "--out", str(path)])
            rows = [json.loads(s) for s in (path / "train.jsonl").read_text().splitlines()]
            if not rows or any(row["train_loss"] <= 0 for row in rows):
                raise ArithmeticError(name)
            return rows

        def match(left, right):
            torch.testing.assert_close(left[0]["train_loss"], right[0]["train_loss"])

        for step, stage, expected in ((100, 1, .001), (20000, 1, 0.), (1, 2, 1e-6), (101, 2, .0001)):
            torch.testing.assert_close(rate(step, stage), expected)
        match(*[train("tiny-" + arm, "tiny", "--arm", arm) for arm in ("muon", "yho")])
        train("scout", "qwen", "--phase", "scout")
        parent = str(root / "scout/step-3.pt")
        pair = ["qwen", "--parent", parent, "--phase"]
        match(*[train("pair-" + arm, *pair, "pair", "--arm", arm) for arm in ("muon", "yho")])
        long = [*pair, "long", "--arm", "yho", "--epsilon", ".001"]
        fixed = train("fixed", *long)
        fresh = train("fresh", *long, "--refresh", "--fork", str(root / "fixed"))
        for a, b in zip(fixed[:4], fresh[:4]):
            match([a], [b])
        if [row["step"] for row in fresh if row["refresh"]] != [7]:
            raise RuntimeError("Incorrect fork phase")
        first = []
        for arm in ("muon", "yho"):
            base = ["decoder", "--arm", arm, "--stage"]
            first.append(train(arm, *base, "1"))
            second = train(arm + "-resume", *base, "2", "--parent", str(root / arm / "final.pt"))
            if [row["step"] for row in first[-1] + second if row["refresh"]] != (
                    [1, 3, 5] if arm == "yho" else []):
                raise RuntimeError("Incorrect cache phase after resume")
        match(*first)
        print("PASS: matched starts, continuations, RMS, schedules and cache phase")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cpu")
    check(parser.parse_args().device)
