from functools import lru_cache
from pathlib import Path

import pandas as pd
import pytest
import requests

import categorize
import chatbot
import discover_categories
import evaluate_replies
import src.classifier as classifier
import src.generator as generator
import src.llm as llm
import src.orders_api as orders_api
import src.responder as responder
from src.config import Settings

EMAILS_PATH = Path(__file__).resolve().parent.parent / "data" / "emails.csv"
# Every module that reads `settings` at call time (each one holds its own reference).
SETTINGS_READERS = [
    llm, responder, classifier, generator, orders_api, chatbot, categorize, discover_categories, evaluate_replies,
]


@pytest.fixture(autouse=True)
def llm_off(monkeypatch):
    """Tests never depend on the developer's .env: no LLM and no orders API unless a test enables it itself."""
    for module in SETTINGS_READERS:
        monkeypatch.setattr(module, "settings", Settings())


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    """No test can send a real request; tests that need one replace requests.post themselves."""

    def blocked(*args, **kwargs):
        raise RuntimeError("network call in a test: replace requests.post in the test")

    monkeypatch.setattr(requests, "post", blocked)


@lru_cache(maxsize=1)
def _emails() -> pd.DataFrame:
    if not EMAILS_PATH.exists():
        pytest.skip("data/emails.csv is not in the public repository")
    return pd.read_csv(EMAILS_PATH).set_index("id")


@pytest.fixture
def email():
    """email(id) -> email text from data/emails.csv."""
    return lambda email_id: _emails().loc[email_id, "email_text"]


@pytest.fixture
def subject():
    """subject(id) -> subject from data/emails.csv."""
    return lambda email_id: _emails().loc[email_id, "subject"]


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    """Without the private e-mail data, tests that read it are reported as skipped, not failed."""
    outcome = yield
    report = outcome.get_result()
    if call.excinfo is not None and call.excinfo.errisinstance(FileNotFoundError) and "data" in str(call.excinfo.value):
        if not EMAILS_PATH.exists():
            report.outcome = "skipped"
            report.longrepr = (str(item.path), item.location[1] or 0, "Skipped: private e-mail data is not in the repository")
