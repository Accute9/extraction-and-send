"""Stage 1: split + classify. One LLM call per email.

Reads raw email text and extracts structural facts only: how many distinct
requests, what type each one is, and the envelope-level facts (policy
number as stated, sender role, flags, inferred line of business). Does NOT
extract per-request fields -- that's Stage 2 (src/agent/extract.py), once
each request's type is already known and its exact schema can be picked.
"""

from __future__ import annotations

import argparse

from openai import OpenAI
from pydantic import BaseModel

from src.config import load_config, resolve_path
from src.llm import call_structured, make_openrouter_client
from src.schema import Flag, GeneratedEmail, LineOfBusiness, RequestType, SenderRole

REQUEST_TYPE_GUIDE = """
- vehicle_add: customer wants to add a vehicle to their auto policy.
- vehicle_remove: customer wants to remove/take a vehicle off their auto policy (sold, totaled, traded in).
- proof_of_insurance: customer (or their lender/lienholder) wants a document -- ID card, dec page, or
  evidence of insurance (EOI) -- sent to themselves or a third party such as a lender.
- address_change: a new mailing address, a new garaging address for a vehicle, or (homeowners only) a new
  residence -- that last one means they moved to a different insured property, which is a bigger deal.
- cancellation: customer wants to cancel their policy, or is asking about a non-renewal notice they got.
- billing: a question about premium, a failed payment, a refund, changing the payment plan, or autopay.
- claim_status: either reporting a brand-new loss (first notice of loss) or asking about an existing
  claim's status, payment timing, a rental car, or submitting documents.
""".strip()


class DetectedRequest(BaseModel):
    request_id: str
    type: RequestType
    source_span: str


class ClassifyOutput(BaseModel):
    policy_number: str | None = None
    policy_number_as_written: str | None = None
    sender_role: SenderRole
    flags: list[Flag] = []
    inferred_line_of_business: LineOfBusiness | None = None
    requests: list[DetectedRequest] = []


def build_prompt(email_text: str) -> str:
    return f"""You are the first stage of an insurance servicing-inbox triage pipeline. Read the email below
and extract structural facts only -- another stage handles the details of each request.

Email:
---
{email_text}
---

Extract:
- policy_number: the policy number, normalized -- uppercase, with a dash after the 2-letter prefix,
  regardless of case, spacing, or a trailing hedge like "i think" / "not sure" / ", i believe" (e.g.
  "pa1234567, i think" -> "PA-1234567"; "pa0000018 i think" -> "PA-0000018"). The hedge is part of the
  customer's phrasing, not part of the number -- strip it along with normalizing case/dash. Only fix
  formatting/case; never change a digit the customer actually wrote, even if it looks like it might be a
  typo -- you can't know that, and guessing a "corrected" digit would be worse than passing through what
  they actually said. Null if the customer never mentions one.
- policy_number_as_written: the policy number exactly as the customer wrote it, typos and hedges like
  "i think" included verbatim. Null if not mentioned.
- sender_role: "insured" (the policyholder), "agent_broker", "lienholder" (a lender/finance company), or
  "third_party" (anyone else, e.g. someone involved in an accident).
- flags: zero or more of "attorney_mentioned", "doi_complaint" (a Department of Insurance complaint
  mentioned or threatened), "injury" (someone was hurt), "urgent_deadline". These are escalation signals,
  not politeness -- reserve urgent_deadline for a consequence EXTERNAL to this request simply taking a
  normal amount of time to process: a legal deadline, a court date, a lender's deadline tied to loan
  default, a sale that falls through without the document, something bad that happens even if we act
  reasonably promptly. It is NOT urgent_deadline when:
  - the customer is just expressing ordinary eagerness -- "ASAP", "as soon as possible", "if you could get
    to this soon", "a bit of a time crunch", "I kinda need it by [date]" -- with no consequence beyond this
    same request being delayed;
  - the customer is worried about the very outcome THIS request is meant to resolve -- e.g. worried their
    coverage will lapse because of the payment problem they're reporting right now, or stressed about a
    document deadline that this same request will satisfy. That worry is the normal stakes of the issue
    being reported, not a separate escalation signal on top of it.
  A plain deadline date on a request (e.g. when a document is needed, or when a payment is due) is a
  normal fact, not this flag.
- inferred_line_of_business: "personal_auto" or "homeowners" based on content clues (a car/vehicle vs. a
  house/property). Null if you can't tell.
- requests: one entry per distinct ask in the email. If the email restates, clarifies, or follows up on the
  SAME underlying ask (e.g. confirming a date it already gave, or adding "let me know if you need anything
  else"), that is still ONE request, not a second one. In particular, a customer cancelling their policy who
  also asks how/whether they'll get a refund is NOT asking a second, separate billing question -- refund
  details are part of what a cancellation resolves (there's a refund_method field on the cancellation
  itself), so that's still one cancellation request, not a cancellation plus a billing request. For each: a
  request_id ("r1", "r2", ... in the order they appear), a type (exactly one from the guide below), and
  source_span -- the exact substring of the email that expresses this request.

Request type guide:
{REQUEST_TYPE_GUIDE}
"""


def classify_email(
    client: OpenAI, model: str, email_text: str, max_retries: int = 3, temperature: float | None = None
) -> ClassifyOutput:
    prompt = build_prompt(email_text)
    return call_structured(client, model, prompt, ClassifyOutput, "classify_output", max_retries, temperature)


def load_emails(path) -> list[GeneratedEmail]:
    emails = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            emails.append(GeneratedEmail.model_validate_json(line))
    return emails


def main() -> None:
    config = load_config()
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=5, help="number of emails to classify (smoke test)")
    args = parser.parse_args()

    client = make_openrouter_client()
    agent_config = config["agent"]
    model = agent_config["model"]
    max_retries = agent_config.get("max_retries", 3)

    emails = load_emails(resolve_path(config, "emails"))[: args.limit]
    for email in emails:
        text = f"Subject: {email.subject}\n\n{email.body}"
        result = classify_email(client, model, text, max_retries)
        print(f"=== {email.email_id} ===")
        print(result.model_dump_json(indent=2))
        print()


if __name__ == "__main__":
    main()
