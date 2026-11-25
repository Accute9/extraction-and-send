"""Pipeline vs. the golden set: fails if accuracy drops below a floor.

Unlike test_rules.py, this hits the real LLM (classify + extract), so it's
the one test here with a cost and a skip condition. A single run per case,
not run.py's k=5 -- this tests whether the canonical answer is right, not
confidence calibration (that's src/eval/confidence.py's job on a bigger
sample).
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest
from dotenv import load_dotenv

load_dotenv()

from src.agent.classify import classify_email
from src.agent.extract import extract_request
from src.config import load_config
from src.llm import make_openrouter_client
from src.lookup import PolicyIndex
from src.rules import apply_rules
from src.schema import EmailRecord, GeneratedEmail, LookupStatus, Policy, Source

GOLDEN_PATH = Path(__file__).parent / "golden" / "cases.jsonl"
# Below README's stated README rulebook, these golden cases are hand-picked
# for full branch coverage, not representativeness -- so the bar here is
# looser than the real calibrated threshold in config.yaml. This just
# catches regressions (a change that breaks a whole category), not meant to
# be the accuracy number reported anywhere.
MIN_ACCURACY = 0.70

pytestmark = pytest.mark.skipif(
    not os.environ.get("OPENROUTER_API_KEY"), reason="OPENROUTER_API_KEY not set -- skipping live-LLM golden test"
)


def load_cases() -> list[dict]:
    with open(GOLDEN_PATH, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f]


@pytest.fixture(scope="module")
def client():
    return make_openrouter_client()


@pytest.fixture(scope="module")
def model():
    return load_config()["agent"]["model"]


def run_case(client, model, case: dict) -> tuple[str, str]:
    """Returns (predicted_action, expected_action) for one golden case."""
    email = GeneratedEmail.model_validate(case["email"])
    record = EmailRecord.model_validate(case["record"])
    policy = Policy.model_validate(case["policy"]) if case["policy"] else None
    index = PolicyIndex([policy] if policy else [])

    text = f"Subject: {email.subject}\n\n{email.body}"
    classify_result = classify_email(client, model, text, max_retries=3, temperature=0.0)

    lookup_status = index.lookup_status(classify_result.policy_number)
    pseudo_record = EmailRecord(
        email_id=email.email_id,
        received_date=email.received_date,
        sender_email="unknown@agent.local",
        sender_role=classify_result.sender_role,
        policy_number=classify_result.policy_number,
        flags=classify_result.flags,
        requests=[],
        source=Source.generated,
    )

    if not classify_result.requests:
        return "NO_REQUEST_DETECTED", case["expected_action"]

    detected = classify_result.requests[0]
    extracted = extract_request(
        client, model, detected.type, text, detected.source_span, detected.request_id, email.received_date,
        max_retries=3, temperature=0.0,
    )
    rule_policy = policy if lookup_status == LookupStatus.found else None
    result = apply_rules(pseudo_record, extracted, rule_policy, lookup_status)
    return result.action.value, case["expected_action"]


def test_golden_set_accuracy(client, model):
    cases = load_cases()
    assert cases, "golden set is empty"

    results = [run_case(client, model, case) for case in cases]
    correct = sum(1 for predicted, expected in results if predicted == expected)
    accuracy = correct / len(results)

    failures = [f"{c['email']['email_id']}: predicted={p!r} expected={e!r}" for c, (p, e) in zip(cases, results) if p != e]
    assert accuracy >= MIN_ACCURACY, (
        f"golden set accuracy {accuracy:.0%} ({correct}/{len(results)}) below floor {MIN_ACCURACY:.0%}\n"
        + "\n".join(failures)
    )
