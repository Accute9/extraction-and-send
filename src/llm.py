"""Shared LLM plumbing: an OpenRouter client, and structured JSON output
from a Pydantic model via OpenAI-style strict json_schema responses.
"""

from __future__ import annotations

import os
import time
from typing import TypeVar

from dotenv import load_dotenv
from openai import OpenAI
from pydantic import BaseModel

T = TypeVar("T", bound=BaseModel)


def make_openrouter_client() -> OpenAI:
    load_dotenv()
    api_key = os.environ.get("OPENROUTER_API_KEY")
    if not api_key:
        raise SystemExit("OPENROUTER_API_KEY is not set. Add it to .env before running this step.")
    return OpenAI(base_url="https://openrouter.ai/api/v1", api_key=api_key)


def strict_json_schema(model: type[BaseModel]) -> dict:
    """Build an OpenAI strict-structured-outputs schema from a Pydantic model.

    Strict mode requires every object -- including nested ones under $defs --
    to set additionalProperties=False and list every property as required.
    "required" just means the key must be present; it's compatible with
    Optional fields, which stay expressed as a nullable type. "default" is
    stripped defensively -- not part of the strict-mode keyword subset.
    """
    schema = model.model_json_schema()

    def fix(node: object) -> None:
        if isinstance(node, dict):
            node.pop("default", None)
            if "properties" in node:
                node["additionalProperties"] = False
                node["required"] = list(node["properties"].keys())
            for value in node.values():
                fix(value)
        elif isinstance(node, list):
            for item in node:
                fix(item)

    fix(schema)
    return schema


def call_structured(
    client: OpenAI,
    model: str,
    prompt: str,
    schema_model: type[T],
    schema_name: str,
    max_retries: int = 3,
    temperature: float | None = None,
) -> T:
    last_error: Exception | None = None
    for attempt in range(max_retries):
        try:
            kwargs = {} if temperature is None else {"temperature": temperature}
            response = client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": prompt}],
                response_format={
                    "type": "json_schema",
                    "json_schema": {"name": schema_name, "schema": strict_json_schema(schema_model), "strict": True},
                },
                **kwargs,
            )
            content = response.choices[0].message.content
            if not content:
                raise RuntimeError("LLM returned no content")
            return schema_model.model_validate_json(content)
        except Exception as e:  # rate limits, transient API errors, malformed output
            last_error = e
            time.sleep(2**attempt)
    raise RuntimeError(f"structured call ({schema_name}) failed after {max_retries} attempts: {last_error}")
