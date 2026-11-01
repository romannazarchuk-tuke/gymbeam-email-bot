"""The chatbot end to end in rules-only mode: no LLM, orders API mocked, real dataset emails."""

import re

import pytest

import src.responder as responder
from src.classifier import Classified, classify_rules
from src.faq import load_faq
from src.orders_api import CancelResult
from src.responder import RETURN_ADDRESS, TEMPLATES, respond
from src.taxonomy import Category


@pytest.fixture
def cancel_calls(monkeypatch):
    """Mock cancel_order. Set calls.result to change the API answer."""

    class Calls(list):
        result = CancelResult(outcome="cancelled", refund_amount=45.99, message="ok")

    calls = Calls()

    def fake_cancel(order_number: str) -> CancelResult:
        calls.append(order_number)
        return calls.result

    monkeypatch.setattr(responder, "cancel_order", fake_cancel)
    return calls


@pytest.fixture
def bot(email, subject, cancel_calls):
    """bot(id) -> BotResult for a dataset email, rules-only."""
    return lambda email_id: respond(subject(email_id), email(email_id), use_llm=False)


@pytest.mark.parametrize("email_id", [45, 197])  # 197 is also a repeat complaint: legal wins first
def test_legal_escalates_without_reply(bot, cancel_calls, email_id):
    result = bot(email_id)
    assert result.kind == "agent_message"
    assert result.reason.startswith("ESCALATION (legal)")
    assert cancel_calls == []


def test_cancel_one_number(bot, cancel_calls):
    result = bot(12)
    assert cancel_calls == ["45726"]
    assert result.kind == "customer_reply"
    assert "45726 bola zrušená" in result.text
    # the amount is shown as the API returned it (the mock returns 45.99 for every order)
    assert "Vrátime ti 45,99 €." in result.text
    # just the confirmation: the refund_time FAQ is about returned goods, not cancellations
    assert load_faq()["refund_time"].answer_sk not in result.text
    assert result.text == "\n\n".join(
        [
            TEMPLATES["greeting"],
            TEMPLATES["cancelled"].format(order="45726", amount="45,99"),
            TEMPLATES["signature"],
        ]
    )


@pytest.mark.parametrize("refund", [None, 0.0, -5.0, float("nan"), float("inf")])
def test_cancel_without_valid_amount_has_no_amount_sentence(bot, cancel_calls, refund):
    cancel_calls.result = CancelResult(outcome="cancelled", refund_amount=refund, message="ok")
    result = bot(12)
    assert TEMPLATES["cancelled_no_amount"].format(order="45726") in result.text
    assert "Vrátime" not in result.text and "€" not in result.text


def test_cancel_pending_payment_has_no_amount(bot, cancel_calls):
    # nothing was paid, so nothing is refunded, even if the API sends refund_amount
    cancel_calls.result = CancelResult(
        outcome="cancelled", previous_status="pending_payment", refund_amount=45.99, message="ok"
    )
    result = bot(12)
    assert TEMPLATES["cancelled_no_amount"].format(order="45726") in result.text
    assert "Vrátime" not in result.text and "45,99" not in result.text and "€" not in result.text
    assert responder.cancelled_body("45726", 45.99, "pending_payment") == (
        "Tvoja objednávka 45726 bola zrušená.", []
    )


def test_cancel_processing_keeps_amount(bot, cancel_calls):
    cancel_calls.result = CancelResult(
        outcome="cancelled", previous_status="processing", refund_amount=45.99, message="ok"
    )
    assert "Vrátime ti 45,99 €." in bot(12).text


def test_cancelled_body_facts_for_generation():
    assert responder.cancelled_body("45726", 12.5) == (
        "Tvoja objednávka 45726 bola zrušená. Vrátime ti 12,50 €.", ["12,50", "€"]
    )
    assert responder.cancelled_body("45726", None) == ("Tvoja objednávka 45726 bola zrušená.", [])


def test_cancel_imperative_reaches_api(cancel_calls):
    # No subject: "Zrušenie" there would match the old rule and hide the imperative.
    result = respond("", "Zrušte prosím objednávku 69743", use_llm=False)
    assert result.category == "order_cancellation"
    assert cancel_calls == ["69743"]


@pytest.mark.parametrize(
    "text", ["Zrušte objednávku, PSČ 81101.", "Zrušte objednávku, volajte 0905 45892"]
)
def test_postal_code_or_phone_never_cancels(cancel_calls, text):
    respond("", text, use_llm=False)
    assert cancel_calls == []


@pytest.mark.parametrize(
    "text", ["Obj. 45892 zrušte", "Zrušte objednávku č. 45892", "Zrušte objednávku 45892, PSČ 81101."]
)
def test_marked_order_number_still_cancels(cancel_calls, text):
    result = respond("", text, use_llm=False)
    assert result.reason == "cancelled via orders API"
    assert cancel_calls == ["45892"]


NEGATED_CANCELS = [
    "Nechcem zrušiť objednávku 45892, len potrebujem faktúru.",  # invented example from the review
    "Nechcem, aby ste ju zrušili, objednávka 45892.",
    "Objednávku 45892 nerušte, prosím.",
    "Objednávku 45892 netreba zrušiť.",
    "Objednávku 45892 nie je potrebné zrušiť.",
    "Objednávku 45892 nemusíte zrušiť.",
    "Objednávku 45892 nepotrebujem stornovať.",
    "Nechcem obj. 45892 zrušiť.",  # the dot of "obj." does not end the sentence
]


@pytest.mark.parametrize("text", NEGATED_CANCELS)
def test_negated_cancel_is_not_classified_as_cancellation(text):
    assert classify_rules("", text) is not Category.ORDER_CANCELLATION


@pytest.mark.parametrize("text", NEGATED_CANCELS)
def test_negated_cancel_escalates(monkeypatch, cancel_calls, text):
    # Force the label (an LLM could still say order_cancellation) to test the guard itself.
    monkeypatch.setattr(
        responder, "classify", lambda *args: Classified(Category.ORDER_CANCELLATION, "rules", "forced")
    )
    result = respond("", text, use_llm=False)
    assert result.kind == "agent_message"
    assert result.reason == "cancel negated - needs a human"
    assert cancel_calls == []


@pytest.mark.parametrize("email_id", [163, 138, 200])  # a negation, but in another sentence
def test_negation_in_another_sentence_still_cancels(email, subject, bot, cancel_calls, email_id):
    assert classify_rules(subject(email_id), email(email_id)) is Category.ORDER_CANCELLATION
    result = bot(email_id)
    assert result.reason == "cancelled via orders API"
    assert len(cancel_calls) == 1


def test_cancel_two_numbers_escalates(bot, cancel_calls):
    result = bot(4)
    assert result.kind == "agent_message"
    assert cancel_calls == []


@pytest.mark.parametrize("email_id", [96, 199])
def test_cancel_or_change_is_never_cancelled(bot, cancel_calls, email_id):
    result = bot(email_id)
    assert result.kind == "agent_message"
    assert cancel_calls == []


@pytest.mark.parametrize("email_id", [96, 199])
def test_cancel_or_change_guard(monkeypatch, email, subject, cancel_calls, email_id):
    # Rules classify 199 as "unsure"; force order_cancellation to test the guard itself.
    monkeypatch.setattr(
        responder, "classify",
        lambda *args: Classified(Category.ORDER_CANCELLATION, "rules", "forced"),
    )
    result = respond(subject(email_id), email(email_id), use_llm=False)
    assert result.reason == "cancel or change? needs a human"
    assert cancel_calls == []


@pytest.mark.parametrize(
    "status, state, on_the_way",
    [("sent", "už bola odoslaná", True), ("delivered", "už bola doručená", False),
     ("received", "už bola prevzatá", False)],
)
def test_cancel_not_cancellable(email, subject, cancel_calls, status, state, on_the_way):
    cancel_calls.result = CancelResult(outcome="not_cancellable", current_status=status, message="x")
    result = respond(subject(12), email(12), use_llm=False)
    assert result.kind == "customer_reply"
    assert state in result.text
    assert ("Keď ti príde" in result.text) is on_the_way  # "when it arrives" only while on the way
    assert RETURN_ADDRESS in result.text and "„Vratka“" in result.text and "45726" in result.text


@pytest.mark.parametrize("status", [None, "unknown_status", "processing"])
def test_cancel_not_cancellable_unexpected_status(email, subject, cancel_calls, status):
    cancel_calls.result = CancelResult(outcome="not_cancellable", current_status=status, message="x")
    assert respond(subject(12), email(12), use_llm=False).kind == "agent_message"


def test_cancel_not_found(email, subject, cancel_calls):
    cancel_calls.result = CancelResult(outcome="not_found", message="x")
    result = respond(subject(12), email(12), use_llm=False)
    assert result.kind == "customer_reply"
    assert "Skontroluj" in result.text


def test_cancel_api_error_escalates(email, subject, cancel_calls):
    cancel_calls.result = CancelResult(outcome="error", message="orders_api_timeout")
    result = respond(subject(12), email(12), use_llm=False)
    assert result.kind == "agent_message"
    assert "orders_api_timeout" in result.reason


def test_return_instructions(bot):
    result = bot(7)
    assert result.kind == "customer_reply"
    assert result.text.count(RETURN_ADDRESS) == 1
    assert "„Vratka“" in result.text and "71863" in result.text


def test_return_form_question_gets_the_form_answer(email, subject):
    # 263: "musím vyplniť nejaký formulár?" - the entry no longer repeats the address, so it is not skipped
    result = respond(subject(263), email(263), use_llm=False, category=Category.RETURN_REFUND)
    assert result.reason == "return instructions + faq return_form_and_reason"
    assert load_faq()["return_form_and_reason"].answer_sk in result.text
    assert result.text.count(RETURN_ADDRESS) == 1


def test_no_faq_entry_repeats_the_return_address():
    assert all(RETURN_ADDRESS not in entry.answer_sk for entry in load_faq().values())
    assert "return_how" not in load_faq()


def test_gift_return_goes_to_agent(bot):
    result = bot(69)  # "potrebujem vrátiť darčekový balíček"
    assert result.kind == "agent_message"
    assert result.category == "return_refund"
    assert result.reason.startswith("return of a gift item")
    assert RETURN_ADDRESS not in result.text


@pytest.mark.parametrize("email_id", [125, 141, 230])
def test_health_question_reply_and_note(bot, email_id):
    result = bot(email_id)
    assert result.kind == "customer_reply"
    assert result.agent_note == "health question, escalated"
    assert "výživový poradca" in result.text and "lekár" in result.text
    # no amounts, grams or scoops
    assert not re.search(r"\d", result.text)
    assert not re.search(r"\bg\b|gram|odmer", result.text.lower())


def test_angry_reply_starts_with_calming_phrase(bot):
    result = bot(54)  # angry complaint
    assert result.kind == "customer_reply"
    assert result.text.startswith(f"{TEMPLATES['greeting']}\n\n{TEMPLATES['calming']}")


def test_angry_status_question_goes_to_agent(bot):
    result = bot(1)  # angry, but order status has no API: no reply, the agent sees the flag
    assert result.kind == "agent_message"
    assert "angry" in result.reason


def test_repeat_complaint_escalates(bot):
    result = bot(238)
    assert result.kind == "agent_message"
    assert result.reason == "repeat complaint"


def test_complaint_never_gets_faq(email, subject, cancel_calls):
    # "peniaze" is a refund_time keyword: it must not be appended to a complaint
    result = respond(subject(89), email(89), use_llm=False)
    assert result.category == "complaint"
    assert "14 dní" not in result.text


@pytest.mark.parametrize("email_id", [23, 118])  # spam and a partnership request
def test_non_customer_not_split_without_llm(bot, email_id):
    result = bot(email_id)
    assert result.category == "non_customer"
    # email 23 is also angry: " [angry]" is appended
    assert result.reason.startswith("non-customer - not split without the LLM, forward to a human")
    assert result.needs_human is True


def test_spam_not_classified_by_rules(bot):
    assert bot(51).kind == "agent_message"


def test_order_status_goes_to_agent(bot):
    result = bot(28)
    assert result.kind == "agent_message"
    assert "74158" in result.text


def test_general_faq_answer_verbatim(bot):
    result = bot(70)
    assert result.kind == "customer_reply"
    assert load_faq()["payment_methods"].answer_sk in result.text


def test_cancel_without_number_asks_for_it_and_notes_the_agent(bot, cancel_calls):
    result = bot(68)  # cancel an order a friend made, no order number
    assert result.kind == "customer_reply"
    assert TEMPLATES["ask_order_number"] in result.text
    assert "ozve sa ti náš kolega" in result.text
    assert result.agent_note == responder.NO_ORDER_NUMBER_NOTE
    assert result.needs_human is True
    assert cancel_calls == []
