"""Pydantic schemas for LLM output."""

from typing import Literal

from pydantic import BaseModel, Field, model_validator

from src.taxonomy import Category

Kind = Literal[
    "spam_or_scam", "partnership", "sponsorship_or_event", "other",
    "damaged", "wrong_item", "missing_item", "expired_or_defective", "process_question",
]
NON_CUSTOMER_KINDS = ("spam_or_scam", "partnership", "sponsorship_or_event", "other")
COMPLAINT_KINDS = ("damaged", "wrong_item", "missing_item", "expired_or_defective", "process_question")
# One source for the prompt and the schema. Narrow on purpose: the calming phrase is for real anger.
ANGRY_DEFINITION = (
    "true if the customer is clearly angry, upset or insulting (e.g. insults, threats to leave, strong "
    "frustration); mild disappointment or a polite complaint is NOT angry."
)
# Same pattern as angry: OR-ed with the regex flag, so it only adds the doctor/advisor referral.
HEALTH_DEFINITION = (
    "true if the customer asks about health, supplement dosing or how much to take, medication, pregnancy, "
    "illness or food allergies; allergies to clothing or materials are NOT health."
)
# Backs up the keyword check (src/guardrails.py), which runs first; one source is enough to escalate.
LEGAL_DEFINITION = (
    "true only if the customer threatens or mentions legal steps or authorities: court, lawsuit, lawyer or "
    "attorney (advokát), consumer protection, trade inspection (SOI, ČOI), police report; NOT a legal entity "
    "(právnická osoba), NOT a request for an invoice or company details"
)
_KINDS_BY_CATEGORY ={Category.NON_CUSTOMER: NON_CUSTOMER_KINDS, Category.COMPLAINT: COMPLAINT_KINDS}


class Classification(BaseModel):
    category: Category
    kind: Kind | None = None
    language: Literal["sk", "cs", "en", "de", "other"]
    reason: str = Field(max_length=250, description="Why this category, in English, max 20 words.")
    angry: bool = Field(default=False, description=ANGRY_DEFINITION)
    health: bool = Field(default=False, description=HEALTH_DEFINITION)
    legal: bool = Field(default=False, description=LEGAL_DEFINITION)

    @model_validator(mode="after")
    def kind_fits_category(self) -> "Classification":
        """A wrong combination fails validation, so chat_json() retries with this message as feedback."""
        allowed = _KINDS_BY_CATEGORY.get(self.category)
        if allowed is None:
            if self.kind is not None:
                raise ValueError(f"kind must be null for category {self.category.value}, got {self.kind!r}")
        elif self.kind not in allowed:
            raise ValueError(
                f"kind {self.kind!r} is not allowed for category {self.category.value}; "
                f"use one of: {', '.join(allowed)}"
            )
        return self
