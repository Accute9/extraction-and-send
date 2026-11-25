"""Does confidence predict correctness? Reliability + threshold tuning.

Run on the CALIBRATION split only -- this is where the threshold gets
picked. Reporting these same numbers on the set used to pick the threshold
would overstate how well the threshold generalizes; src/eval/score.py run
against the TEST split (with the chosen threshold) is the real report.
"""

from __future__ import annotations

import argparse
import json

from src.config import load_config, resolve_path
from src.eval.score import load_jsonl
from src.lookup import PolicyIndex
from src.rules import apply_rules
from src.schema import EmailRecord, Policy, Ticket

N_BINS = 5


def collect_points(tickets: list[Ticket], records: list[EmailRecord], policies: list[Policy]) -> list[dict]:
    """One point per (request, confidence, correct) -- the unit confidence is scored at."""
    records_by_id = {r.email_id: r for r in records}
    index = PolicyIndex(policies)
    points = []

    for ticket in tickets:
        record = records_by_id.get(ticket.email_id)
        if record is None:
            continue
        true_policy = index.get(record.policy_number)
        true_lookup = index.lookup_status(record.policy_number)

        gt_by_type: dict[str, list] = {}
        for req in record.requests:
            result = apply_rules(record, req, true_policy if true_lookup.value == "found" else None, true_lookup)
            gt_by_type.setdefault(req.type.value, []).append(result)

        for pred in ticket.requests:
            candidates = gt_by_type.get(pred.type.value, [])
            correct = bool(candidates) and pred.action == candidates[0].action
            points.append({"email_id": ticket.email_id, "type": pred.type.value, "confidence": pred.confidence, "correct": correct})

    return points


def reliability_bins(points: list[dict], n_bins: int = N_BINS) -> tuple[list[dict], float]:
    bins = [[] for _ in range(n_bins)]
    for p in points:
        idx = min(int(p["confidence"] * n_bins), n_bins - 1)
        bins[idx].append(p)

    bin_stats = []
    ece = 0.0
    total = len(points)
    for i, b in enumerate(bins):
        lo, hi = i / n_bins, (i + 1) / n_bins
        if not b:
            bin_stats.append({"range": [lo, hi], "n": 0, "avg_confidence": None, "accuracy": None})
            continue
        avg_conf = sum(p["confidence"] for p in b) / len(b)
        acc = sum(p["correct"] for p in b) / len(b)
        bin_stats.append({"range": [lo, hi], "n": len(b), "avg_confidence": avg_conf, "accuracy": acc})
        ece += (len(b) / total) * abs(acc - avg_conf)

    return bin_stats, ece


def tradeoff_curve(points: list[dict]) -> list[dict]:
    """Sweep every observed confidence value as a candidate threshold: share of
    requests that would be auto-handled at that threshold, and accuracy on
    that share. Sorted by threshold descending (strictest first)."""
    thresholds = sorted({p["confidence"] for p in points}, reverse=True)
    curve = []
    total = len(points)
    for t in thresholds:
        auto = [p for p in points if p["confidence"] >= t]
        acc = sum(p["correct"] for p in auto) / len(auto) if auto else None
        curve.append({"threshold": t, "share_auto": len(auto) / total, "accuracy_on_auto": acc})
    return curve


def pick_threshold(curve: list[dict], target_accuracy: float) -> dict:
    """Smallest threshold (maximum auto share) that still meets the accuracy bar."""
    eligible = [c for c in curve if c["accuracy_on_auto"] is not None and c["accuracy_on_auto"] >= target_accuracy]
    if not eligible:
        return {"threshold": 1.0, "share_auto": 0.0, "accuracy_on_auto": None, "met_target": False}
    best = min(eligible, key=lambda c: c["threshold"])
    return {**best, "met_target": True}


def main() -> None:
    config = load_config()
    parser = argparse.ArgumentParser()
    parser.add_argument("--tickets", required=True, help="path to run.py's --out JSONL file (calibration split)")
    parser.add_argument("--target-accuracy", type=float, default=0.95, help="accuracy bar for the auto-handled share")
    parser.add_argument("--out", required=True, help="path to write the JSON report")
    args = parser.parse_args()

    tickets = load_jsonl(args.tickets, Ticket)
    records = load_jsonl(resolve_path(config, "records"), EmailRecord)
    policies = load_jsonl(resolve_path(config, "policies"), Policy)

    points = collect_points(tickets, records, policies)
    bins, ece = reliability_bins(points)
    curve = tradeoff_curve(points)
    recommendation = pick_threshold(curve, args.target_accuracy)

    report = {
        "n_points": len(points),
        "ece": ece,
        "reliability_bins": bins,
        "tradeoff_curve": curve,
        "target_accuracy": args.target_accuracy,
        "recommended_threshold": recommendation,
    }
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, default=str)

    print(f"n={len(points)} ECE={ece:.3f}")
    if recommendation["met_target"]:
        print(
            f"recommended threshold={recommendation['threshold']:.2f} -> "
            f"{recommendation['share_auto']:.0%} auto-handled at {recommendation['accuracy_on_auto']:.0%} accuracy"
        )
    else:
        print(f"no threshold on this calibration set reaches {args.target_accuracy:.0%} accuracy on any auto share")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
