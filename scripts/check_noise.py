"""Compare complete EVA-0 noise runs with Tables 1 and 2 of arXiv:2605.18867."""

import argparse
import json
from math import isclose
from pathlib import Path

NOISE = ("gaussian_noise", "shot_noise", "impulse_noise")
PAPER = {
    ("vit_base", "single"): (61.8, 63.0, 63.8),
    ("vit_base", "continual"): (61.8, 63.6, 64.2),
    ("resnet50_gn", "single"): (37.0, 38.2, 37.9),
    ("resnet50_gn", "continual"): (37.0, 40.4, 39.5),
}


def check(report):
    args = report["args"]
    required = dict(method="eva-0", batch_size=64, seed=2020, level=5, max_batches=None)
    if any(args[k] != v for k, v in required.items()):
        raise ValueError("Expected a full EVA-0 run at batch size 64, seed 2020, severity 5")
    scores = report["results"]
    if tuple(scores)[:3] != NOISE:
        raise ValueError(f"Expected the first three domains to be {NOISE}")
    key = args["arch"], args["setting"]
    if key not in PAPER:
        raise ValueError(f"Unknown backbone or protocol: {key}")
    matched = True
    for name, target in zip(NOISE, PAPER[key]):
        row = scores[name]
        if (
            row["samples"] != 50000
            or not isinstance(row["correct"], int)
            or not 0 <= row["correct"] <= row["samples"]
        ):
            raise ValueError(f"Incomplete or invalid results for {name}")
        measured = 100 * row["correct"] / row["samples"]
        if not isclose(row["top1"], measured, rel_tol=0, abs_tol=1e-8):
            raise ValueError(f"Inconsistent top1 and correct count for {name}")
        match = round(measured, 1) == target
        print(*key, name, f"{measured:.3f}  paper {target:.1f}", "OK" if match else "DIFF")
        matched &= match
    return matched


def check_reports(reports, require_all=False):
    keys = [(r["args"]["arch"], r["args"]["setting"]) for r in reports]
    if len(set(keys)) != len(keys):
        raise ValueError("Expected at most one report per backbone and protocol")
    if require_all and set(keys) != set(PAPER):
        raise ValueError("Expected both backbones in single and continual settings")
    results = [check(report) for report in reports]
    return all(results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--all", action="store_true", help="Require all four evaluation reports")
    parser.add_argument("reports", nargs="+", type=Path)
    args = parser.parse_args()
    try:
        matched = check_reports([json.loads(path.read_text()) for path in args.reports], args.all)
    except (KeyError, ValueError, TypeError, OSError) as error:
        parser.error(str(error))
    raise SystemExit(0 if matched else 1)
