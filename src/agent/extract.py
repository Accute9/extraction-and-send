"""Stage 2: extract fields. One LLM call per request, type-specific schema.

Stage 1 (classify.py) already said what type a request is and roughly
where in the email it lives. This stage's only job is pulling that type's
specific fields out of the text. The single biggest risk here is NOT
missing a field -- it's the opposite: guessing a plausible-sounding value
for something the customer never actually stated. The eval scores that as
an error on purpose (see README: "guessing a value when the record says
it's absent counts as an error"), so the prompt leans hard on "leave it
null" rather than treating that as a minor caveat.
"""

from __future__ import annotations

import argparse

from openai import OpenAI

from src.agent.classify import ClassifyOutput, classify_email, load_emails
from src.config import load_config, resolve_path
from src.llm import call_structured, make_openrouter_client
from src.schema import REQUEST_TYPE_MODELS, RequestBase, RequestType

FIELD_GUIDES: dict[RequestType, str] = {
    RequestType.vehicle_add: """
- year, make, model: the vehicle being added.
- vin: exactly 17 characters, never contains I, O, or Q. If the customer never gives a VIN, leave it null
  -- do not invent one.
- effective_date: when the coverage should start.
- coverage_requested: "liability_only", "full", or "same_as_existing" (customer says "same as my other
  car" or similar, without specifying liability vs. full).
- lienholder: the finance/leasing company, only if the vehicle is financed or leased.
- primary_driver: who will mainly drive it, only if stated.
- usage: "commute", "pleasure", or "business" -- only set this if the customer actually says what it's
  used for; don't assume commute just because that's common.
- garaging_address: only if explicitly different from their mailing address.
""",
    RequestType.vehicle_remove: """
- vehicle_ref: however the customer identifies the vehicle -- a VIN, or a year/make/model description.
  Copy it as given; don't normalize or guess a VIN from a partial description.
- effective_date: when the removal should take effect. Often in the past (reporting something that
  already happened).
- reason: "sold", "totaled", "traded_in", or "other" -- only set this if a reason is actually given.
""",
    RequestType.proof_of_insurance: """
- document_type: "id_card", "dec_page", or "eoi" (evidence of insurance, usually for a lender).
- recipient_name: who the document is for -- can be the insured themself.
- recipient_contact: an email or mailing address to send it to.
- loan_number: only for an EOI going to a lender. Do not confuse this with the policy number -- if only
  a policy number is mentioned, leave loan_number null.
- deadline: only if the customer states one.
- additional_insured_requested: true only if they're asking to ADD a new person/entity as an insured
  party on the policy (a bigger ask than just getting a document) -- otherwise false.
""",
    RequestType.address_change: """
- new_address: street, city, state, zip -- only include parts the customer actually gave; leave the
  whole object null if no new address is stated at all.
- address_type: "mailing" (where they get mail), "garaging" (where a vehicle is kept), or "residence"
  (they physically moved -- homeowners only).
- move_date: only if stated.
""",
    RequestType.cancellation: """
- initiated_by: "insured_request" (they're asking to cancel) or "nonrenewal_inquiry" (they're asking
  about a non-renewal notice they received -- they are not the one initiating a cancellation).
- requested_cancel_date: the date they want it cancelled. Required if initiated_by is insured_request;
  leave null if not stated.
- reason: "switched_carrier", "sold_vehicle", "moved", "cost", or "other" -- only if a reason is given.
- refund_method: "check", "original_payment", or "unspecified" -- only if they actually say.
""",
    RequestType.billing: """
- billing_issue: "premium_change_inquiry", "payment_failed", "refund_status", "change_payment_plan", or
  "autopay". Pick the one that matches what they're actually asking/reporting.
- amount_referenced: a dollar amount, only if one is mentioned.
- due_date: only if mentioned.
- invoice_number: only if mentioned.
""",
    RequestType.claim_status: """
- is_new_loss: true if this is reporting a brand-new incident (first notice of loss); false if they're
  asking about an existing claim.
- claim_number: required if is_new_loss is false; leave null if is_new_loss is true (there's no claim
  number yet) or if they don't provide one.
- date_of_loss: only if stated.
- loss_type: "collision", "theft", "water", "hail", "fire", or "other" -- only if clear from the text.
- claimant_role: "insured" or "third_party" -- who is making the claim.
- ask: "status", "payment_timing", "rental_car", or "submit_documents" -- what they specifically want to
  know, only if an existing claim (is_new_loss is false).
""",
}


def build_prompt(
    request_type: RequestType, email_text: str, source_span: str, request_id: str, received_date
) -> str:
    guide = FIELD_GUIDES[request_type].strip()
    return f"""You are the second stage of an insurance servicing-inbox triage pipeline. A prior stage
already identified one specific request in this email as type "{request_type.value}". Your only job is to
pull out that request's fields from the text below.

This email was received on {received_date}. If a date field is written without a year (e.g. "October 7th"),
resolve it against that received date to get the correct year -- do not assume any other year.

Full email:
---
{email_text}
---

The request to extract is roughly this part of the email (for context -- the fields you need might be
stated nearby, not only in this exact span):
"{source_span}"

Fields for a "{request_type.value}" request:
{guide}

Critical rule: if the customer did not actually state a value for a field, set it to null. Do not guess,
infer, or fill in a plausible-sounding default. A null you should have filled in is a minor miss; a value
you invented is a worse error -- when in doubt, leave it null.

Set request_id to exactly "{request_id}" and type to exactly "{request_type.value}".
"""


def extract_request(
    client: OpenAI,
    model: str,
    request_type: RequestType,
    email_text: str,
    source_span: str,
    request_id: str,
    received_date,
    max_retries: int = 3,
    temperature: float | None = None,
) -> RequestBase:
    model_cls = REQUEST_TYPE_MODELS[request_type]
    prompt = build_prompt(request_type, email_text, source_span, request_id, received_date)
    result = call_structured(
        client, model, prompt, model_cls, f"extract_{request_type.value}", max_retries, temperature
    )
    return result.model_copy(update={"request_id": request_id, "type": request_type})


def main() -> None:
    config = load_config()
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=5, help="number of emails to run (smoke test)")
    args = parser.parse_args()

    client = make_openrouter_client()
    agent_config = config["agent"]
    model = agent_config["model"]
    max_retries = agent_config.get("max_retries", 3)

    emails = load_emails(resolve_path(config, "emails"))[: args.limit]
    for email in emails:
        text = f"Subject: {email.subject}\n\n{email.body}"
        classify_result: ClassifyOutput = classify_email(client, model, text, max_retries)
        print(f"=== {email.email_id} ===")
        for detected in classify_result.requests:
            request = extract_request(
                client,
                model,
                detected.type,
                text,
                detected.source_span,
                detected.request_id,
                email.received_date,
                max_retries,
            )
            print(request.model_dump_json(indent=2))
        print()


if __name__ == "__main__":
    main()
