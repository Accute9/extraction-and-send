"""Score run.py's ticket output against ground truth. No LLM judge -- a
ticket's action is right or wrong against what src/rules.py would compute
from the real record, deterministically.

This is a first cut: action/lookup_status accuracy + per-mismatch detail,
written as a single JSON report. The fuller breakdown README describes
(precision/recall on request detection, per-field accuracy, confusion
matrices, bootstrap intervals, noise-tag slices) isn't built yet -- see
confidence.py/report.py in the repo layout for where that goes next.
"""

from __future__ import annotations

import argparse
import json

from src.config import load_config, resolve_path
from src.lookup import PolicyIndex
from src.rules import apply_rules
from src.schema import EmailRecord, Policy, Ticket


def load_jsonl(path, model):
    with open(path, "r", encoding="utf-8") as f:
        return [model.model_validate_json(line) for line in f]


def score(tickets: list[Ticket], records: list[EmailRecord], policies: list[Policy]) -> dict:
    records_by_id = {r.email_id: r for r in records}
    index = PolicyIndex(policies)

    mismatches = []
    n_requests = 0
    action_match = 0
    lookup_match = 0
    n_emails = 0

    for ticket in tickets:
        record = records_by_id.get(ticket.email_id)
        if record is None:
            continue
        n_emails += 1

        true_policy = index.get(record.policy_number)
        true_lookup = index.lookup_status(record.policy_number)
        if ticket.lookup_status == true_lookup:
            lookup_match += 1

        # Ground-truth action per request type, computed fresh from rules.py
        # -- never read off the ticket, never hand-authored.
        gt_by_type: dict[str, list] = {}
        for req in record.requests:
            result = apply_rules(record, req, true_policy if true_lookup.value == "found" else None, true_lookup)
            gt_by_type.setdefault(req.type.value, []).append(result)

        for pred in ticket.requests:
            n_requests += 1
            candidates = gt_by_type.get(pred.type.value, [])
            if not candidates:
                mismatches.append(
                    {
                        "email_id": ticket.email_id,
                        "type": pred.type.value,
                        "kind": "request_type_not_in_ground_truth",
                        "predicted_action": pred.action.value,
                        "true_action": None,
                        "predicted_fields": pred.fields,
                        "true_fields": None,
                        "confidence": pred.confidence,
                        "source_span": pred.source_span,
                    }
                )
                continue
            true_result = candidates[0]
            if pred.action == true_result.action:
                action_match += 1
            else:
                mismatches.append(
                    {
                        "email_id": ticket.email_id,
                        "type": pred.type.value,
                        "kind": "action_mismatch",
                        "predicted_action": pred.action.value,
                        "true_action": true_result.action.value,
                        "predicted_fields": pred.fields,
                        "true_fields": {
                            f: str(getattr(req, f))
                            for req in record.requests
                            if req.type.value == pred.type.value
                            for f in type(req).model_fields
                            if f not in ("request_id", "type")
                        },
                        "confidence": pred.confidence,
                        "source_span": pred.source_span,
                        "true_reasons": true_result.reasons,
                    }
                )

    confidences = [t.confidence for t in tickets]
    return {
        "n_emails": n_emails,
        "n_requests": n_requests,
        "lookup_status_accuracy": lookup_match / n_emails if n_emails else None,
        "action_accuracy": action_match / n_requests if n_requests else None,
        "confidence_min": min(confidences) if confidences else None,
        "confidence_max": max(confidences) if confidences else None,
        "confidence_avg": sum(confidences) / len(confidences) if confidences else None,
        "mismatches": mismatches,
    }


def main() -> None:
    config = load_config()
    parser = argparse.ArgumentParser()
    parser.add_argument("--tickets", required=True, help="path to run.py's --out JSONL file")
    parser.add_argument("--out", required=True, help="path to write the JSON report")
    args = parser.parse_args()

    tickets = load_jsonl(args.tickets, Ticket)
    records = load_jsonl(resolve_path(config, "records"), EmailRecord)
    policies = load_jsonl(resolve_path(config, "policies"), Policy)

    report = score(tickets, records, policies)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, default=str)

    print(
        f"{report['n_emails']} emails, {report['n_requests']} requests -- "
        f"lookup {report['lookup_status_accuracy']:.0%}, action {report['action_accuracy']:.0%}, "
        f"{len(report['mismatches'])} mismatches -- wrote {args.out}"
    )


if __name__ == "__main__":
    main()
