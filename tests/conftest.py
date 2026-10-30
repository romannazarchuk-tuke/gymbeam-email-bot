from functools import lru_cache
from pathlib import Path

import pandas as pd
import pytest

import src.llm as llm
import src.responder as responder
from src.config import Settings

EMAILS_PATH = Path(__file__).resolve().parent.parent / "data" / "emails.csv"


@pytest.fixture(autouse=True)
def llm_off(monkeypatch):
    """Tests never depend on the developer's .env: no LLM unless a test enables it itself."""
    monkeypatch.setattr(responder, "settings", Settings())
    monkeypatch.setattr(llm, "settings", Settings())


@lru_cache(maxsize=1)
def _emails() -> pd.DataFrame:
    return pd.read_csv(EMAILS_PATH).set_index("id")


@pytest.fixture
def email():
    """email(id) -> email text from data/emails.csv."""
    return lambda email_id: _emails().loc[email_id, "email_text"]


@pytest.fixture
def subject():
    """subject(id) -> subject from data/emails.csv."""
    return lambda email_id: _emails().loc[email_id, "subject"]
