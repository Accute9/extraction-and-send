"""Write a messy customer-style email for each record: data/emails.jsonl.

One Gemini call per record. The record (src/schema.py EmailRecord) is the
ground truth; the LLM's only job is prose -- which facts to include and how
to phrase them is dictated by the record and its flags[]/noise[] tags, not
left to the model's judgment. Whether the LLM actually followed that is
checked in validate_emails.py (next step), not here.
"""

from __future__ import annotations

import argparse
import os
import time

from dotenv import load_dotenv
from google import genai
from google.genai import types
from openai import OpenAI
from pydantic import BaseModel

from src.config import load_config, resolve_path
from src.llm import call_structured, make_openrouter_client
from src.schema import EmailRecord, Flag, GeneratedEmail, NoiseTag, RequestBase, SenderRole


class EmailDraft(BaseModel):
    subject: str
    body: str


FLAG_HINTS = {
    Flag.attorney_mentioned: "Mention that you've spoken with (or retained) an attorney about this.",
    Flag.doi_complaint: "Mention that you've filed, or are considering filing, a complaint with the state "
    "Department of Insurance.",
    Flag.injury: "Mention that someone was injured.",
    Flag.urgent_deadline: "Convey real urgency -- you're up against a hard deadline.",
}

NOISE_HINTS = {
    NoiseTag.quoted_thread: "Include a quoted snippet of an earlier email in this thread (lines prefixed with '>').",
    NoiseTag.relative_date: "Phrase any dates you mention in relative terms (e.g. 'next Tuesday', 'last month'), "
    "not as calendar dates.",
    NoiseTag.signature_block: "End with a sign-off / signature block (name, maybe a phone number).",
    NoiseTag.off_topic: "Include one unrelated, rambling aside that has nothing to do with the request.",
}

# Sender role isn't a fact a customer states in a sentence -- it's who's actually
# writing, which a reader (or classifier) can only pick up from voice/signature.
# Without this, "Sender role: lienholder" in the facts list produced emails
# indistinguishable from an insured or generic third party writing the same
# request -- there was no way for Stage 1 to recover a role the text never signals.
SENDER_ROLE_HINTS = {
    SenderRole.lienholder: "Write as a lender/finance company representative, not the policyholder -- make "
    "that identity clear in the email itself (e.g. sign off with a company or department name, or mention "
    "that you hold the loan/lien on this policy), not just by using the word 'lienholder'.",
    SenderRole.agent_broker: "Write as an insurance agent or broker acting on the customer's behalf, not the "
    "policyholder themselves -- make that clear (e.g. 'on behalf of my client', or sign off with an agency "
    "name), not just by using the term 'agent' or 'broker'.",
    SenderRole.third_party: "Write as someone who is NOT the policyholder (e.g. another driver involved in an "
    "incident) -- make that clear in how you write, rather than writing in the policyholder's own voice.",
}


def describe_request(request: RequestBase) -> str:
    data = request.model_dump(mode="json", exclude={"request_id", "type"}, exclude_none=True)
    lines = [f"Request type: {request.type.value}"]
    for key, value in data.items():
        lines.append(f"  {key}: {value}")
    missing = request.missing_fields()
    if missing:
        lines.append(f"  (never mention: {', '.join(missing)} -- the customer doesn't say these)")
    return "\n".join(lines)


def build_prompt(record: EmailRecord) -> str:
    facts = [f"Sender role: {record.sender_role.value}"]
    if record.policy_number_as_written:
        facts.append(f"Policy number, exactly as the customer would write it: {record.policy_number_as_written}")
    else:
        facts.append("The customer does not mention a policy number anywhere.")
    facts.append(f"(context only, don't state this literally) Email is being sent on: {record.received_date}")
    for req in record.requests:
        facts.append(describe_request(req))

    # typo_policy_number has no separate style hint: the typo is already baked into
    # policy_number_as_written above, so there's nothing extra to instruct.
    style_hints = [FLAG_HINTS[f] for f in record.flags] + [
        NOISE_HINTS[t] for t in record.noise if t != NoiseTag.typo_policy_number
    ]
    if record.sender_role in SENDER_ROLE_HINTS:
        style_hints.append(SENDER_ROLE_HINTS[record.sender_role])

    return f"""You are generating a SYNTHETIC training example of a messy customer email to a personal-lines
insurance company's servicing inbox. This is not a real customer, policy, or company.

Write a realistic, somewhat messy email a real customer might send. Requirements:
- Every fact listed below must appear in the email, worded the way a real person would write it -- not a
  bulleted list or a form.
- Do not invent facts that aren't listed (no extra VINs, dates, names, amounts, etc).
- Do not state anything marked "never mention".
- Natural, conversational tone; typos and informal phrasing are fine and encouraged.
- Write any date in the way a real person would (e.g. "10/7", "October 7th", "this Friday") -- never in
  machine format like 2026-10-07.

Facts to include:
{chr(10).join(facts)}

Style requirements:
{chr(10).join(style_hints) if style_hints else "- Ordinary, plainly-worded customer email, no special styling."}

Respond with a subject line and a body.
"""


def call_gemini(client: genai.Client, model: str, prompt: str) -> str:
    response = client.models.generate_content(
        model=model,
        contents=prompt,
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=EmailDraft,
        ),
    )
    if not response.text:
        raise RuntimeError("Gemini returned no text")
    return response.text


def write_one_email(
    client: genai.Client | OpenAI, provider: str, model: str, record: EmailRecord, max_retries: int
) -> GeneratedEmail:
    prompt = build_prompt(record)

    if provider == "openrouter":
        # call_structured handles its own retry/backoff and strict-schema fixup.
        draft = call_structured(client, model, prompt, EmailDraft, "email_draft", max_retries)
        return GeneratedEmail(email_id=record.email_id, received_date=record.received_date, subject=draft.subject, body=draft.body)

    if provider != "gemini":
        raise ValueError(f"unknown email_writer.provider: {provider!r}")

    last_error: Exception | None = None
    for attempt in range(max_retries):
        try:
            text = call_gemini(client, model, prompt)
            draft = EmailDraft.model_validate_json(text)
            return GeneratedEmail(email_id=record.email_id, received_date=record.received_date, subject=draft.subject, body=draft.body)
        except Exception as e:  # rate limits, transient API errors, malformed output
            last_error = e
            time.sleep(2**attempt)
    raise RuntimeError(f"failed to generate email for {record.email_id} after {max_retries} attempts: {last_error}")


def load_records(path) -> list[EmailRecord]:
    records = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            records.append(EmailRecord.model_validate_json(line))
    return records


def main() -> None:
    config = load_config()
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=None, help="only process the first N records (smoke test)")
    args = parser.parse_args()

    load_dotenv()
    ew_config = config["email_writer"]
    provider = ew_config["provider"]
    model = ew_config["model"]

    if provider == "gemini":
        api_key = os.environ.get("GEMINI_API_KEY")
        if not api_key:
            raise SystemExit("GEMINI_API_KEY is not set. Add it to .env before running this step.")
        client: genai.Client | OpenAI = genai.Client(api_key=api_key)
    elif provider == "openrouter":
        client = make_openrouter_client()
    else:
        raise SystemExit(f"unknown email_writer.provider in config.yaml: {provider!r}")

    max_retries = ew_config.get("max_retries", 3)
    rpm = ew_config.get("requests_per_minute", 10)
    min_interval = 60.0 / rpm

    records = load_records(resolve_path(config, "records"))
    if args.limit:
        records = records[: args.limit]

    out_path = resolve_path(config, "emails")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    n_ok = 0
    n_failed = 0
    with open(out_path, "w", encoding="utf-8") as f:
        for i, record in enumerate(records):
            start = time.monotonic()
            try:
                email = write_one_email(client, provider, model, record, max_retries)
                f.write(email.model_dump_json() + "\n")
                n_ok += 1
            except Exception as e:
                print(f"  FAILED {record.email_id}: {e}")
                n_failed += 1
            elapsed = time.monotonic() - start
            if elapsed < min_interval:
                time.sleep(min_interval - elapsed)
            if (i + 1) % 10 == 0:
                print(f"  ... {i + 1}/{len(records)} ({n_ok} ok, {n_failed} failed)")

    print(f"wrote {n_ok} emails to {out_path} ({n_failed} failed)")


if __name__ == "__main__":
    main()
