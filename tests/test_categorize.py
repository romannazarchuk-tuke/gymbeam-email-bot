"""categorize.py output paths: a --limit run never overwrites the deliverable CSV."""

import sys
from pathlib import Path

import pandas as pd
import pytest

import categorize
import src.classifier as classifier
from src.config import Settings

EMAILS_PATH = Path(__file__).resolve().parent.parent / "data" / "emails.csv"


@pytest.fixture
def paths(tmp_path, monkeypatch):
    """Rules-only run on 3 real emails; every path points into tmp_path."""
    emails = tmp_path / "emails.csv"
    pd.read_csv(EMAILS_PATH).head(3).to_csv(emails, index=False)
    monkeypatch.setattr(categorize, "EMAILS_PATH", emails)
    monkeypatch.setattr(categorize, "GOLD_PATH", tmp_path / "no_gold.csv")
    monkeypatch.setattr(categorize, "OUTPUT_PATH", tmp_path / "emails_categorized.csv")
    monkeypatch.setattr(categorize, "LIMIT_OUTPUT_PATH", tmp_path / "emails_categorized.limit.csv")
    monkeypatch.setattr(categorize, "settings", Settings())
    monkeypatch.setattr(classifier, "settings", Settings())
    return categorize


def run(monkeypatch, *args: str) -> None:
    monkeypatch.setattr(sys, "argv", ["categorize.py", *args])
    categorize.main()


def test_limit_writes_only_the_limit_file(paths, monkeypatch):
    paths.OUTPUT_PATH.write_text("previous full run", encoding="utf-8")
    run(monkeypatch, "--limit", "2")
    assert paths.OUTPUT_PATH.read_text(encoding="utf-8") == "previous full run"
    assert len(pd.read_csv(paths.LIMIT_OUTPUT_PATH)) == 2


def test_full_run_writes_the_deliverable(paths, monkeypatch):
    run(monkeypatch)
    assert len(pd.read_csv(paths.OUTPUT_PATH)) == 3
    assert not paths.LIMIT_OUTPUT_PATH.exists()


def test_locked_output_is_saved_to_a_timestamped_file(paths, monkeypatch):
    original = pd.DataFrame.to_csv

    def to_csv(self, path, *args, **kwargs):  # the deliverable is open in Excel
        if Path(path) == paths.OUTPUT_PATH:
            raise PermissionError(13, "Permission denied", str(path))
        return original(self, path, *args, **kwargs)

    monkeypatch.setattr(pd.DataFrame, "to_csv", to_csv)
    run(monkeypatch)
    [saved] = paths.OUTPUT_PATH.parent.glob("emails_categorized.2*.csv")
    assert len(pd.read_csv(saved)) == 3
    assert not paths.OUTPUT_PATH.exists()


@pytest.mark.parametrize("llm_angry, expected", [(True, True), (False, False)])
def test_angry_flag_is_regex_or_llm(monkeypatch, llm_angry, expected):
    calm = "Dobrý deň, kedy príde moja objednávka 45892?"  # the regex finds no anger
    monkeypatch.setattr(
        categorize, "classify",
        lambda *args: classifier.Classified(classifier.Category.ORDER_STATUS, "llm", "x", angry=llm_angry),
    )
    row = pd.Series({"id": 1, "subject": "", "email_text": calm})
    assert categorize.label_email(row)["angry_flag"] is expected


@pytest.mark.parametrize("llm_health, expected", [(True, True), (False, False)])
def test_health_flag_is_regex_or_llm(monkeypatch, llm_health, expected):
    text = "Koľko kreatínu mám brať pri tréningu 4x týždenne?"  # the regex finds no health words
    monkeypatch.setattr(
        categorize, "classify",
        lambda *args: classifier.Classified(classifier.Category.PRODUCT_QUESTION, "llm", "x", health=llm_health),
    )
    row = pd.Series({"id": 1, "subject": "", "email_text": text})
    assert categorize.label_email(row)["health_flag"] is expected
