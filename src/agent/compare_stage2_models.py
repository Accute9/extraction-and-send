"""One-off comparison: does model choice matter for Stage 2 (field extraction)?

Same idea as compare_stage1_models.py, but isolates extract.py from classify.py
by using the ground-truth request type directly (data/records.jsonl) instead of
chaining through Stage 1's own classification -- a Stage 1 misclassification
would otherwise make Stage 2 extract against the wrong schema entirely, which
tests something else. This project's records are one-request-per-email, so
there's no span ambiguity to worry about either; the whole email body stands
in for source_span.

Reports, per model:
- field_accuracy: fraction of fields that exactly match the ground truth
- hallucination_rate: of the fields that are null in the ground truth, what
  fraction came back non-null (the error the README explicitly calls worse
  than a miss)
- miss_rate: of the fields that are non-null in the ground truth, what
  fraction came back null
- confidence: how often k runs agree with each other on the full field set
"""

from __future__ import annotations

import argparse
from collections import Counter

from src.agent.extract import extract_request
from src.config import load_config, resolve_path
from src.llm import make_openrouter_client
from src.schema import EmailRecord, GeneratedEmail, RequestBase


def load_records(path) -> dict[str, EmailRecord]:
    records = {}
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            r = EmailRecord.model_validate_json(line)
            records[r.email_id] = r
    return records


def load_emails(path) -> list[GeneratedEmail]:
    emails = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            emails.append(GeneratedEmail.model_validate_json(line))
    return emails


def field_dict(request: RequestBase) -> dict:
    return request.model_dump(mode="json", exclude={"request_id", "type"})


def freeze(value):
    """Make a JSON-shaped value hashable (dict/list -> nested tuples) for Counter()."""
    if isinstance(value, dict):
        return tuple(sorted((k, freeze(v)) for k, v in value.items()))
    if isinstance(value, list):
        return tuple(freeze(v) for v in value)
    return value


def majority_signature(request: RequestBase) -> tuple:
    return freeze(field_dict(request))


def evaluate_model(client, model: str, emails, records, k: int, max_retries: int) -> dict:
    correct = total = 0
    hallucinated = null_truth_count = 0
    missed = nonnull_truth_count = 0
    agreement_sum = 0.0
    n_requests = 0

    for email in emails:
        record = records[email.email_id]
        email_text = f"Subject: {email.subject}\n\n{email.body}"

        for request in record.requests:
            truth = field_dict(request)

            runs: list[RequestBase] = []
            for _ in range(k):
                try:
                    runs.append(
                        extract_request(
                            client,
                            model,
                            request.type,
                            email_text,
                            email.body,
                            request.request_id,
                            email.received_date,
                            max_retries,
                        )
                    )
                except Exception as e:
                    print(f"    skip {email.email_id}/{request.request_id}: {e}")

            if not runs:
                continue
            n_requests += 1

            signatures = [majority_signature(r) for r in runs]
            maj_sig = Counter(signatures).most_common(1)[0][0]
            agreement_sum += sum(1 for s in signatures if s == maj_sig) / len(runs)

            for r in runs:
                predicted = field_dict(r)
                for key, truth_value in truth.items():
                    total += 1
                    pred_value = predicted.get(key)
                    if pred_value == truth_value:
                        correct += 1
                    if truth_value is None:
                        null_truth_count += 1
                        if pred_value is not None:
                            hallucinated += 1
                    else:
                        nonnull_truth_count += 1
                        if pred_value is None:
                            missed += 1

    return {
        "n_requests": n_requests,
        "field_accuracy": correct / max(total, 1),
        "hallucination_rate": hallucinated / max(null_truth_count, 1),
        "miss_rate": missed / max(nonnull_truth_count, 1),
        "confidence": agreement_sum / max(n_requests, 1),
    }


def main() -> None:
    config = load_config()
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", default="openai/gpt-4o-mini,anthropic/claude-haiku-4.5")
    parser.add_argument("--limit", type=int, default=20, help="number of emails to sample")
    parser.add_argument("--k", type=int, default=5, help="repeated runs per request")
    args = parser.parse_args()

    client = make_openrouter_client()
    max_retries = config["agent"].get("max_retries", 3)

    emails = load_emails(resolve_path(config, "emails"))[: args.limit]
    records = load_records(resolve_path(config, "records"))

    for model in args.models.split(","):
        print(f"=== {model} ===")
        result = evaluate_model(client, model, emails, records, args.k, max_retries)
        print(
            f"  n_requests={result['n_requests']}\n"
            f"  field_accuracy={result['field_accuracy']:.2f}\n"
            f"  hallucination_rate={result['hallucination_rate']:.2f}\n"
            f"  miss_rate={result['miss_rate']:.2f}\n"
            f"  confidence={result['confidence']:.2f}"
        )
        print()


if __name__ == "__main__":
    main()
