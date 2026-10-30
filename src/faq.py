"""Verified FAQ answers from src/faq.yaml. Unverified drafts are never loaded."""

from datetime import date
from pathlib import Path

import yaml
from pydantic import BaseModel, Field, field_validator, model_validator

from src.extract import normalize

FAQ_PATH = Path(__file__).with_name("faq.yaml")


class FaqEntry(BaseModel):
    id: str = Field(min_length=1)
    topic: str = Field(min_length=1)
    keywords: list[str] = Field(min_length=1)
    answer_sk: str = Field(min_length=1)
    source_url: str = Field(min_length=1)
    checked_on: date  # a verified entry must say when Roman checked the source
    verified: bool

    @field_validator("keywords")
    @classmethod
    def keywords_are_normalized(cls, keywords: list[str]) -> list[str]:
        # Rules mode matches keywords against normalized email text, so "dobierka" works but "Dobierka" never would.
        for keyword in keywords:
            if keyword != normalize(keyword):
                raise ValueError(f"keyword {keyword!r} is not normalized")
        return keywords

    @model_validator(mode="after")
    def verified_answer_has_no_todo(self) -> "FaqEntry":
        # TODO marks a fact (price, number of days) still to be checked on the website.
        if self.verified and "TODO" in self.answer_sk:
            raise ValueError(f"verified FAQ entry {self.id!r} still contains TODO")
        return self


def load_faq(path: Path = FAQ_PATH) -> dict[str, FaqEntry]:
    """Verified entries by id. Raises on an invalid verified entry or a duplicate id."""
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or []
    entries: dict[str, FaqEntry] = {}
    for item in raw:
        if item.get("verified") is not True:
            continue
        entry = FaqEntry.model_validate(item)
        if entry.id in entries:
            raise ValueError(f"duplicate FAQ id {entry.id!r}")
        entries[entry.id] = entry
    return entries
