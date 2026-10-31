"""The only module that talks to an LLM (any OpenAI-compatible endpoint)."""

import json
import re
from functools import lru_cache

import openai
from pydantic import BaseModel, ValidationError

from src.config import settings

TIMEOUT_SECONDS = 120  # some models "think" before answering
MAX_RETRIES = 5  # SDK retries with backoff on network errors, 429 and 5xx
MAX_ERROR_CHARS = 500

JSON_INSTRUCTION = (
    "Reply with ONLY one JSON object, no other text. "
    "It must match this JSON Schema:\n{schema}"
)

_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL)


class LLMResult(BaseModel):
    data: BaseModel | None = None
    error: str | None = None
    attempts: int = 0


@lru_cache(maxsize=1)
def _client() -> openai.OpenAI:
    return openai.OpenAI(
        base_url=settings.LLM_BASE_URL,
        api_key=settings.LLM_API_KEY or "not-needed",  # local servers need no key
        timeout=TIMEOUT_SECONDS,
        max_retries=MAX_RETRIES,
    )


def wrap_untrusted(text: str) -> str:
    """Mark customer text as data so the prompt can tell the model to ignore instructions in it."""
    return f"<email>\n{text}\n</email>"


def extract_json(reply: str) -> dict:
    """Return the first JSON object in the reply, ignoring markdown fences and surrounding text."""
    fenced = _FENCE_RE.search(reply)
    if fenced:
        reply = fenced.group(1)
    start = reply.find("{")
    if start == -1:
        raise ValueError("no JSON object found in the reply")
    obj, _ = json.JSONDecoder().raw_decode(reply[start:])
    if not isinstance(obj, dict):
        raise ValueError("reply is not a JSON object")
    return obj


def chat_json(
    system: str, user: str, schema: type[BaseModel], max_attempts: int = 3, model: str | None = None
) -> LLMResult:
    """model None = settings.LLM_MODEL."""
    if not settings.llm_enabled:
        return LLMResult(error="llm_unavailable: not_configured")

    schema_text = json.dumps(schema.model_json_schema(), ensure_ascii=False)
    messages = [
        {"role": "system", "content": system + "\n\n" + JSON_INSTRUCTION.format(schema=schema_text)},
        {"role": "user", "content": user},
    ]
    last_error = ""
    last_type = ""

    for attempt in range(1, max_attempts + 1):
        try:
            response = _client().chat.completions.create(
                model=model or settings.LLM_MODEL,
                messages=messages,
                temperature=0,
            )
        except openai.OpenAIError as exc:
            # Only the class name: the message may contain the URL or key.
            return LLMResult(error=f"llm_unavailable: {type(exc).__name__}", attempts=attempt)

        reply = response.choices[0].message.content or ""
        try:
            data = schema.model_validate(extract_json(reply))
            return LLMResult(data=data, attempts=attempt)
        except (ValueError, ValidationError) as exc:  # JSONDecodeError is a ValueError
            # The full message goes back to the model only; it may quote the reply (and so the email).
            last_error = str(exc)[:MAX_ERROR_CHARS]
            last_type = type(exc).__name__
            messages.append({"role": "assistant", "content": reply})
            messages.append({
                "role": "user",
                "content": f"Your JSON was invalid: {last_error}. "
                "Return only valid JSON matching the schema.",
            })

    # Only the error type: this string ends up in agent lines and CSVs.
    return LLMResult(error=f"invalid_output: {last_type}", attempts=max_attempts)
