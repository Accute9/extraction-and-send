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
from src.schema import EmailRecord, Flag, GeneratedEmail, NoiseTag, RequestBase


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


def call_openrouter(client: OpenAI, model: str, prompt: str) -> str:
    schema = EmailDraft.model_json_schema()
    schema["additionalProperties"] = False  # required by OpenAI structured-outputs strict mode
    response = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        response_format={
            "type": "json_schema",
            "json_schema": {"name": "email_draft", "schema": schema, "strict": True},
        },
    )
    content = response.choices[0].message.content
    if not content:
        raise RuntimeError("OpenRouter returned no content")
    return content


def write_one_email(
    client: genai.Client | OpenAI, provider: str, model: str, record: EmailRecord, max_retries: int
) -> GeneratedEmail:
    prompt = build_prompt(record)
    last_error: Exception | None = None
    for attempt in range(max_retries):
        try:
            if provider == "gemini":
                text = call_gemini(client, model, prompt)
            elif provider == "openrouter":
                text = call_openrouter(client, model, prompt)
            else:
                raise ValueError(f"unknown email_writer.provider: {provider!r}")
            draft = EmailDraft.model_validate_json(text)
            return GeneratedEmail(email_id=record.email_id, subject=draft.subject, body=draft.body)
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
        api_key = os.environ.get("OPENROUTER_API_KEY")
        if not api_key:
            raise SystemExit("OPENROUTER_API_KEY is not set. Add it to .env before running this step.")
        client = OpenAI(base_url="https://openrouter.ai/api/v1", api_key=api_key)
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
