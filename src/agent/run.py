"""Full pipeline: classify -> lookup -> extract -> rules -> Ticket.

Run design: the pipeline is executed k times per email (config `routing.k`).
Run 0 is canonical -- its output IS the ticket's content (fields, action,
etc). Runs 1..k-1 exist only to measure how often an independent rerun
agrees with that outcome; that agreement rate is the confidence number.
This is deliberately not a 5-way vote -- there's no sensible way to
"merge" five independently-extracted VINs into a consensus value, so
nothing tries to.

Request alignment across runs: Stage 1 can detect a different NUMBER of
requests between runs for the same email (it's already shown it can
oversplit). A canonical request is matched to its counterpart in another
run by type first, then by word-overlap of source_span if that run found
more than one of the same type. In this project's actual generated data
(one request per email, by generator design) this is almost always
trivial; the heuristic mainly covers the agent's own classification
instability, not the data's.

Confidence is NOT self-agreement alone. A --limit 20 sample showed the
model hallucinate a field (copying the policy number into claim_number)
identically across all 5 reruns -- confidence 1.0, wrong anyway. Self-
agreement only catches genuine uncertainty, not a consistent mistake. So
a second signal, "grounding" (see GROUNDED_FIELDS / check_grounding),
checks that extraction-only fields with no other validation actually
appear in the email text; a grounding failure floors confidence to 0.0
regardless of how consistently the model agreed with itself.

Sampling temperature also matters for what self-agreement even measures:
run 0 (canonical) is greedy (temperature=0.0) so the ticket's content is
the model's best single answer, while runs 1..k-1 sample at temperature=1.0
so disagreement reflects real uncertainty rather than re-running the same
near-deterministic call k times and calling the resulting unanimity
"confidence."
"""

from __future__ import annotations

import argparse
import re
from collections import Counter

from openai import OpenAI

from src.agent.classify import ClassifyOutput, DetectedRequest, classify_email, load_emails
from src.agent.extract import extract_request
from src.config import load_config, resolve_path
from src.eval.split import split_for
from src.llm import make_openrouter_client
from src.lookup import PolicyIndex
from src.rules import RuleResult, apply_rules
from src.schema import (
    Action,
    EmailRecord,
    GeneratedEmail,
    LookupStatus,
    Policy,
    RequestBase,
    RequestType,
    Route,
    Source,
    Ticket,
    TicketRequest,
)

# Fields worth a grounding check: free-form IDs the model can only get right
# by reading them off the email, never by inference. Fields like `reason` or
# `ask` (picked from a closed enum) aren't here -- there's no "evidence span"
# for a classification, only for a copied value. amount_referenced is numeric
# but normalizes the same way (strips "$"/"," before comparing), so a dollar
# figure the model invented rather than read is caught the same way.
GROUNDED_FIELDS: dict[RequestType, tuple[str, ...]] = {
    RequestType.claim_status: ("claim_number",),
    RequestType.vehicle_add: ("vin",),
    RequestType.vehicle_remove: ("vehicle_ref",),
    RequestType.proof_of_insurance: ("loan_number", "recipient_contact"),
    RequestType.billing: ("invoice_number", "amount_referenced"),
}


def _normalize(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", s.lower())


def _amount_grounded(value: float, email_text: str) -> bool:
    # String-normalizing a float is fragile (242.0 vs "$242" -- a trailing
    # .0 the model adds doesn't mean it invented the number). Instead parse
    # every number-looking substring in the text and compare numerically.
    for match in re.findall(r"\d[\d,]*\.?\d*", email_text):
        try:
            if abs(float(match.replace(",", "")) - value) < 0.01:
                return True
        except ValueError:
            continue
    return False


def check_grounding(extracted: RequestBase, email_text: str, policy_number: str | None) -> list[str]:
    """Return the names of fields that look hallucinated rather than read off the email.

    Two checks, both cheap and specific to the failure actually observed:
    1. The value never appears in the email text at all (a pure invention).
    2. The value equals the policy number -- the one observed hallucination
       (claim_number copied from policy_number) passes check 1 since the
       policy number IS in the text, just not as a claim number.
    """
    fields = GROUNDED_FIELDS.get(extracted.type, ())
    norm_text = _normalize(email_text)
    norm_policy = _normalize(policy_number) if policy_number else None

    ungrounded = []
    for field in fields:
        value = getattr(extracted, field, None)
        if not value:
            continue
        if isinstance(value, (int, float)):
            if not _amount_grounded(float(value), email_text):
                ungrounded.append(field)
            continue
        norm_value = _normalize(str(value))
        if norm_policy and norm_value == norm_policy:
            ungrounded.append(field)
        elif norm_value not in norm_text:
            ungrounded.append(field)
    return ungrounded


def load_policies(path) -> list[Policy]:
    policies = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            policies.append(Policy.model_validate_json(line))
    return policies


class RunRequest:
    """One request's outcome from a single pipeline run (not yet confidence-scored)."""

    def __init__(
        self, detected: DetectedRequest, extracted: RequestBase, rule_result: RuleResult, ungrounded_fields: list[str]
    ):
        self.detected = detected
        self.extracted = extracted
        self.rule_result = rule_result
        self.ungrounded_fields = ungrounded_fields

    def signature(self) -> tuple:
        return (self.detected.type.value, self.rule_result.action.value, tuple(sorted(self.extracted.missing_fields())))


def run_once(
    client: OpenAI,
    model: str,
    email: GeneratedEmail,
    policy_index: PolicyIndex,
    max_retries: int,
    temperature: float | None = None,
) -> tuple[ClassifyOutput, list[RunRequest]]:
    text = f"Subject: {email.subject}\n\n{email.body}"
    classify_result = classify_email(client, model, text, max_retries, temperature)

    policy = policy_index.get(classify_result.policy_number)
    lookup_status = policy_index.lookup_status(classify_result.policy_number)
    if (
        lookup_status == LookupStatus.found
        and classify_result.inferred_line_of_business is not None
        and classify_result.inferred_line_of_business != policy.line_of_business
    ):
        lookup_status = LookupStatus.lob_mismatch

    # Adapter: rules.py's signature takes an EmailRecord, since it was built
    # against the ground-truth records. Only flags/sender_role/received_date
    # are actually read -- the rest is bookkeeping to satisfy the type.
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

    outcomes: list[RunRequest] = []
    for detected in classify_result.requests:
        extracted = extract_request(
            client, model, detected.type, text, detected.source_span, detected.request_id,
            email.received_date, max_retries, temperature,
        )
        rule_policy = policy if lookup_status == LookupStatus.found else None
        result = apply_rules(pseudo_record, extracted, rule_policy, lookup_status)
        ungrounded = check_grounding(extracted, text, classify_result.policy_number)
        outcomes.append(RunRequest(detected, extracted, result, ungrounded))

    return classify_result, outcomes


def _span_overlap(a: str, b: str) -> float:
    words_a, words_b = set(a.lower().split()), set(b.lower().split())
    if not words_a or not words_b:
        return 0.0
    return len(words_a & words_b) / len(words_a | words_b)


def find_match(canonical: RunRequest, candidates: list[RunRequest]) -> RunRequest | None:
    same_type = [c for c in candidates if c.detected.type == canonical.detected.type]
    if not same_type:
        return None
    if len(same_type) == 1:
        return same_type[0]
    return max(same_type, key=lambda c: _span_overlap(canonical.detected.source_span, c.detected.source_span))


def compute_confidence(canonical: RunRequest, other_runs: list[list[RunRequest]]) -> float:
    if not other_runs:
        return 1.0
    agreements = 0
    for run_outcomes in other_runs:
        match = find_match(canonical, run_outcomes)
        if match is not None and match.signature() == canonical.signature():
            agreements += 1
    return agreements / len(other_runs)


def route_for(action: Action, confidence: float, threshold: float) -> Route:
    if action == Action.escalate:
        return Route.human
    return Route.auto if confidence >= threshold else Route.review


def build_ticket(
    email: GeneratedEmail,
    canonical: ClassifyOutput,
    canonical_outcomes: list[RunRequest],
    other_runs: list[list[RunRequest]],
    lookup_status: LookupStatus,
    threshold: float,
) -> Ticket:
    ticket_requests: list[TicketRequest] = []
    for outcome in canonical_outcomes:
        confidence = compute_confidence(outcome, other_runs)
        reasons = list(outcome.rule_result.reasons)
        if outcome.ungrounded_fields:
            # A field the model can only get right by reading it off the email,
            # not by inference, that doesn't actually appear there -- floor
            # confidence regardless of self-agreement (see module docstring).
            confidence = 0.0
            reasons.append(f"confidence floored: ungrounded field(s) {outcome.ungrounded_fields}")
        route = route_for(outcome.rule_result.action, confidence, threshold)
        ticket_requests.append(
            TicketRequest(
                type=outcome.detected.type,
                source_span=outcome.detected.source_span,
                fields=outcome.extracted.model_dump(mode="json", exclude={"request_id", "type"}),
                missing_fields=outcome.extracted.missing_fields(),
                action=outcome.rule_result.action,
                action_args=outcome.rule_result.action_args,
                reasons=reasons,
                confidence=confidence,
                route=route,
            )
        )

    if ticket_requests:
        email_confidence = min(r.confidence for r in ticket_requests)
        severity = {Route.human: 2, Route.review: 1, Route.auto: 0}
        email_route = max((r.route for r in ticket_requests), key=lambda r: severity[r])
    else:
        # Canonical run detected nothing -- don't silently produce an empty
        # auto-handled ticket; a no-op classification is itself a failure
        # worth a human's attention.
        email_confidence = 0.0
        email_route = Route.review

    return Ticket(
        email_id=email.email_id,
        policy_number=canonical.policy_number,
        inferred_line_of_business=canonical.inferred_line_of_business,
        sender_role=canonical.sender_role,
        flags=canonical.flags,
        requests=ticket_requests,
        lookup_status=lookup_status,
        confidence=email_confidence,
        route=email_route,
    )


def process_email(
    client: OpenAI, model: str, email: GeneratedEmail, policy_index: PolicyIndex, k: int, threshold: int, max_retries: int
) -> Ticket:
    runs: list[tuple[ClassifyOutput, list[RunRequest]]] = []
    for i in range(k):
        # Canonical run (i=0) is greedy -- the ticket's actual content should
        # be the model's best single answer, not a random sample. The other
        # k-1 runs sample at a real temperature so agreement reflects genuine
        # uncertainty instead of replaying the same deterministic call k times.
        temperature = 0.0 if i == 0 else 1.0
        try:
            runs.append(run_once(client, model, email, policy_index, max_retries, temperature))
        except Exception as e:
            print(f"    run failed for {email.email_id}: {e}")

    if not runs:
        raise RuntimeError(f"all {k} runs failed for {email.email_id}")

    canonical, canonical_outcomes = runs[0]
    other_runs = [outcomes for _, outcomes in runs[1:]]

    policy = policy_index.get(canonical.policy_number)
    lookup_status = policy_index.lookup_status(canonical.policy_number)
    if (
        lookup_status == LookupStatus.found
        and canonical.inferred_line_of_business is not None
        and policy is not None
        and canonical.inferred_line_of_business != policy.line_of_business
    ):
        lookup_status = LookupStatus.lob_mismatch

    return build_ticket(email, canonical, canonical_outcomes, other_runs, lookup_status, threshold)


def main() -> None:
    config = load_config()
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=5, help="number of emails to run (smoke test)")
    parser.add_argument("--out", type=str, default=None, help="write tickets as JSONL to this path")
    parser.add_argument(
        "--split", choices=["calibration", "test"], default=None, help="only run emails in this split"
    )
    args = parser.parse_args()

    client = make_openrouter_client()
    agent_config = config["agent"]
    model = agent_config["model"]
    max_retries = agent_config.get("max_retries", 3)
    k = config["routing"]["k"]
    threshold = config["routing"]["confidence_threshold"]

    policy_index = PolicyIndex(load_policies(resolve_path(config, "policies")))
    emails = load_emails(resolve_path(config, "emails"))
    if args.split:
        seed = config["seed"]
        emails = [e for e in emails if split_for(e.email_id, seed) == args.split]
    emails = emails[: args.limit]

    out_f = open(args.out, "w", encoding="utf-8") if args.out else None
    try:
        for email in emails:
            ticket = process_email(client, model, email, policy_index, k, threshold, max_retries)
            print(f"=== {email.email_id} ===")
            print(ticket.model_dump_json(indent=2))
            print()
            if out_f:
                out_f.write(ticket.model_dump_json() + "\n")
    finally:
        if out_f:
            out_f.close()


if __name__ == "__main__":
    main()
