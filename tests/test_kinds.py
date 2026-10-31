"""The LLM's kind label for non_customer and complaint emails: classify is patched, no network."""

import pytest
from pydantic import ValidationError

import chatbot
import src.responder as responder
from src.classifier import Classified
from src.guardrails import Flags
from src.responder import respond
from src.schemas import Classification
from src.taxonomy import Category

SPAM_ID = 23  # phishing: "váš účet bude zablokovaný", no order number


def force(monkeypatch, category: Category, kind: str | None):
    monkeypatch.setattr(
        responder, "classify", lambda *args: Classified(category, "llm", "forced", kind=kind)
    )


# --- Classification validator ---------------------------------------------------

@pytest.mark.parametrize(
    "category, kind",
    [
        (Category.NON_CUSTOMER, "spam_or_scam"),
        (Category.NON_CUSTOMER, "other"),
        (Category.COMPLAINT, "missing_item"),
        (Category.COMPLAINT, "process_question"),
        (Category.ORDER_STATUS, None),
    ],
)
def test_kind_fits_category(category, kind):
    assert Classification(category=category, kind=kind, language="sk", reason="x").kind == kind


@pytest.mark.parametrize(
    "category, kind",
    [
        (Category.NON_CUSTOMER, "damaged"),  # complaint kind on non_customer
        (Category.COMPLAINT, "spam_or_scam"),  # non_customer kind on complaint
        (Category.ORDER_STATUS, "missing_item"),
        (Category.ORDER_STATUS, "partnership"),
        (Category.NON_CUSTOMER, None),  # required
        (Category.COMPLAINT, None),  # required
    ],
)
def test_wrong_kind_fails_validation(category, kind):
    with pytest.raises(ValidationError, match="kind"):
        Classification(category=category, kind=kind, language="sk", reason="x")


# --- non_customer -----------------------------------------------------------------

@pytest.mark.parametrize(
    "kind, reason, needs_human",
    [
        ("spam_or_scam", "spam - archived automatically, no human needed", False),
        ("partnership", "partnership - forward to a human", True),
        ("sponsorship_or_event", "sponsorship or event - forward to a human", True),
        ("other", "non-customer, other - forward to a human", True),
        (None, "non-customer - not split without the LLM, forward to a human", True),
    ],
)
def test_non_customer_kind_decides_message(monkeypatch, email, subject, kind, reason, needs_human):
    force(monkeypatch, Category.NON_CUSTOMER, kind)
    result = respond(subject(SPAM_ID), email(SPAM_ID))
    assert result.kind == "agent_message"
    assert result.reason.startswith(reason)  # email 23 is also angry: " [angry]" is appended
    assert result.needs_human is needs_human


def test_spam_with_order_number_goes_to_human(monkeypatch, email):
    force(monkeypatch, Category.NON_CUSTOMER, "spam_or_scam")
    result = respond("", email(SPAM_ID) + " Objednávka 45892.")
    assert result.order_numbers == ["45892"]
    assert result.reason.startswith("possible spam - forward to a human")
    assert result.needs_human is True


def test_spam_with_legal_word_goes_to_human(monkeypatch, email):
    force(monkeypatch, Category.NON_CUSTOMER, "spam_or_scam")
    result = respond("", email(SPAM_ID) + " Inak to dám na súd.")
    assert result.reason.startswith("ESCALATION (legal)")  # the legal check runs before classification
    assert result.needs_human is True


def test_spam_with_legal_flag_in_handler():
    # respond() never gets here with a legal flag; the handler still refuses to archive it
    flags = Flags(legal=True, angry=False, health=False, order_numbers=[])
    result = responder._non_customer(Category.NON_CUSTOMER, flags, "spam_or_scam")
    assert result.reason == "possible spam - forward to a human"
    assert result.needs_human is True


def test_chatbot_prints_system_message_for_archived_spam(monkeypatch, email, subject):
    force(monkeypatch, Category.NON_CUSTOMER, "spam_or_scam")
    assert chatbot.format_result(respond(subject(SPAM_ID), email(SPAM_ID))).startswith("[SYSTÉMOVÁ SPRÁVA] ")
    force(monkeypatch, Category.NON_CUSTOMER, "partnership")
    assert chatbot.format_result(respond(subject(SPAM_ID), email(SPAM_ID))).startswith("[SPRÁVA PRE CC AGENTA] ")
