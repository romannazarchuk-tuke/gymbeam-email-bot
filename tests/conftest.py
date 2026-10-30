from functools import lru_cache
from pathlib import Path

import pandas as pd
import pytest

EMAILS_PATH = Path(__file__).resolve().parent.parent / "data" / "emails.csv"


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
