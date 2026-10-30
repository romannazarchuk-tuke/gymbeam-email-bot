import pytest
from pydantic import ValidationError

from src.faq import load_faq

ENTRY = """
- id: return_deadline
  topic: returns
  keywords: ["lehot"]
  answer_sk: {answer}
  source_url: https://eshop.example/content/najcastejsie-otazky
  checked_on: "{checked_on}"
  verified: {verified}
"""


def write_faq(tmp_path, answer="Tovar môžeš vrátiť do 30 dní.", checked_on="2026-10-30", verified="true"):
    path = tmp_path / "faq.yaml"
    path.write_text(ENTRY.format(answer=answer, checked_on=checked_on, verified=verified), encoding="utf-8")
    return path


def test_verified_entry_is_loaded(tmp_path):
    assert list(load_faq(write_faq(tmp_path))) == ["return_deadline"]


def test_unverified_entry_is_skipped(tmp_path):
    assert load_faq(write_faq(tmp_path, answer="do TODO dní", checked_on="", verified="false")) == {}


def test_verified_entry_with_todo_is_rejected(tmp_path):
    with pytest.raises(ValidationError, match="TODO"):
        load_faq(write_faq(tmp_path, answer="Tovar môžeš vrátiť do TODO dní."))


def test_verified_entry_without_checked_on_is_rejected(tmp_path):
    with pytest.raises(ValidationError, match="checked_on"):
        load_faq(write_faq(tmp_path, checked_on=""))
