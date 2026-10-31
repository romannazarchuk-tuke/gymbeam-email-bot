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
