"""chat_json sends the right model to the endpoint (fake client, no network)."""

from types import SimpleNamespace

import pytest
from pydantic import BaseModel

import src.llm as llm
from src.config import Settings


class Answer(BaseModel):
    ok: bool


class FakeClient:
    def __init__(self):
        self.models: list[str] = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

    def create(self, model, messages, temperature):
        self.models.append(model)
        message = SimpleNamespace(content='{"ok": true}')
        return SimpleNamespace(choices=[SimpleNamespace(message=message)])


@pytest.mark.parametrize("model, expected", [(None, "classify-model"), ("gen-model", "gen-model")])
def test_chat_json_model(monkeypatch, model, expected):
    client = FakeClient()
    monkeypatch.setattr(llm, "settings", Settings(LLM_BASE_URL="http://fake", LLM_MODEL="classify-model"))
    monkeypatch.setattr(llm, "_client", lambda: client)
    result = llm.chat_json("system", "user", Answer, model=model)
    assert result.data == Answer(ok=True)
    assert client.models == [expected]


@pytest.mark.parametrize(
    "reply, error_type",
    [('{"ok": "Objednávka 45892 SECRET_EMAIL_TEXT"}', "ValidationError"), ("SECRET_EMAIL_TEXT", "ValueError")],
)
def test_invalid_output_error_has_only_the_type(monkeypatch, reply, error_type):
    client = FakeClient()
    client.chat.completions.create = lambda model, messages, temperature: SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=reply))]
    )
    monkeypatch.setattr(llm, "settings", Settings(LLM_BASE_URL="http://fake", LLM_MODEL="m"))
    monkeypatch.setattr(llm, "_client", lambda: client)
    result = llm.chat_json("system", "user", Answer)
    assert result.data is None and result.attempts == 3
    assert result.error == f"invalid_output: {error_type}"
    assert "SECRET" not in result.error and "45892" not in result.error
