"""One-off comparison: does a more expensive model fix Stage 1's judgment-call
errors (urgent_deadline false positives, request oversplitting) found during
manual testing? Not part of the production pipeline -- a dev/analysis tool.

For each sampled email, for each candidate model, classify_email() is run k
times and two separate numbers are reported, because they answer different
questions:
- confidence: how often the k runs agree with EACH OTHER (self-consistency)
- accuracy: how often each run's output actually matches the ground-truth
  record (data/records.jsonl)

A model can have high confidence and low accuracy -- that's a model being
consistently wrong, which is exactly the failure this script exists to
surface, not hide behind a confidence number.
"""

from __future__ import annotations

import argparse
from collections import Counter

from src.agent.classify import ClassifyOutput, classify_email, load_emails
from src.config import load_config, resolve_path
from src.llm import make_openrouter_client
from src.schema import EmailRecord


def load_records(path) -> dict[str, EmailRecord]:
    records = {}
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            r = EmailRecord.model_validate_json(line)
            records[r.email_id] = r
    return records


def ground_truth_flags(record: EmailRecord) -> frozenset[str]:
    return frozenset(f.value for f in record.flags)


def ground_truth_types(record: EmailRecord) -> tuple[str, ...]:
    return tuple(sorted(req.type.value for req in record.requests))


def predicted_flags(output: ClassifyOutput) -> frozenset[str]:
    return frozenset(f.value for f in output.flags)


def predicted_types(output: ClassifyOutput) -> tuple[str, ...]:
    return tuple(sorted(req.type.value for req in output.requests))


def majority(items: list) -> object:
    return Counter(items).most_common(1)[0][0]


def evaluate_model(client, model: str, emails, records, k: int, max_retries: int) -> dict:
    flags_correct = 0
    types_correct = 0
    flags_agreement_sum = 0.0
    types_agreement_sum = 0.0
    total_runs = 0
    n_emails = 0

    # Targeted diagnostics for the two specific bugs found during manual testing.
    urgent_fp = 0
    urgent_fp_total = 0
    oversplit_runs = 0

    for email in emails:
        record = records[email.email_id]
        gt_flags = ground_truth_flags(record)
        gt_types = ground_truth_types(record)
        text = f"Subject: {email.subject}\n\n{email.body}"

        runs: list[ClassifyOutput] = []
        for _ in range(k):
            try:
                runs.append(classify_email(client, model, text, max_retries))
            except Exception as e:
                print(f"    skip {email.email_id}: {e}")

        if not runs:
            continue
        n_emails += 1

        run_flags = [predicted_flags(o) for o in runs]
        run_types = [predicted_types(o) for o in runs]
        maj_flags = majority(run_flags)
        maj_types = majority(run_types)

        flags_agreement_sum += sum(1 for f in run_flags if f == maj_flags) / len(runs)
        types_agreement_sum += sum(1 for t in run_types if t == maj_types) / len(runs)

        if "urgent_deadline" not in gt_flags:
            for f in run_flags:
                urgent_fp_total += 1
                if "urgent_deadline" in f:
                    urgent_fp += 1

        for output, f, t in zip(runs, run_flags, run_types):
            total_runs += 1
            if f == gt_flags:
                flags_correct += 1
            if t == gt_types:
                types_correct += 1
            if len(output.requests) > len(record.requests):
                oversplit_runs += 1

    n_runs = max(total_runs, 1)
    return {
        "n_emails": n_emails,
        "flags_accuracy": flags_correct / n_runs,
        "types_accuracy": types_correct / n_runs,
        "flags_confidence": flags_agreement_sum / max(n_emails, 1),
        "types_confidence": types_agreement_sum / max(n_emails, 1),
        "urgent_fp_rate": urgent_fp / max(urgent_fp_total, 1),
        "oversplit_rate": oversplit_runs / n_runs,
    }


def main() -> None:
    config = load_config()
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", default="openai/gpt-4o-mini,anthropic/claude-haiku-4.5")
    parser.add_argument("--limit", type=int, default=20, help="number of emails to sample")
    parser.add_argument("--k", type=int, default=5, help="repeated runs per email")
    args = parser.parse_args()

    client = make_openrouter_client()
    max_retries = config["agent"].get("max_retries", 3)

    emails = load_emails(resolve_path(config, "emails"))[: args.limit]
    records = load_records(resolve_path(config, "records"))

    for model in args.models.split(","):
        print(f"=== {model} ===")
        result = evaluate_model(client, model, emails, records, args.k, max_retries)
        print(
            f"  n_emails={result['n_emails']}\n"
            f"  flags:         accuracy={result['flags_accuracy']:.2f}  confidence={result['flags_confidence']:.2f}\n"
            f"  request_types: accuracy={result['types_accuracy']:.2f}  confidence={result['types_confidence']:.2f}\n"
            f"  urgent_deadline false-positive rate: {result['urgent_fp_rate']:.2f}\n"
            f"  request-oversplit rate: {result['oversplit_rate']:.2f}"
        )
        print()


if __name__ == "__main__":
    main()
