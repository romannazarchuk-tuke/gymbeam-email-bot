"""The LLM's kind label for non_customer and complaint emails: classify is patched, no network."""

import pytest
from pydantic import ValidationError

import chatbot
import src.responder as responder
from src.classifier import Classified
from src.config import Settings
from src.guardrails import Flags, health_flag
from src.orders_api import CancelResult
from src.responder import RETURN_ADDRESS, TEMPLATES, respond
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


@pytest.mark.parametrize("email_id, order", [(13, "59643"), (94, "86235")])  # 94: missing AND damaged
def test_missing_item_goes_to_colleague(monkeypatch, email, subject, email_id, order):
    force(monkeypatch, Category.COMPLAINT, "missing_item")
    result = respond(subject(email_id), email(email_id), use_llm=False)
    assert result.kind == "customer_reply"
    assert TEMPLATES["missing_item_order"].format(order=order) in result.text
    assert RETURN_ADDRESS not in result.text and "Reklamácia" not in result.text
    assert result.agent_note == "missing item - check the shipment"
    assert result.reply_source == "template"


def test_missing_item_without_order_number(monkeypatch):
    force(monkeypatch, Category.COMPLAINT, "missing_item")
    result = respond("Chýba produkt", "V balíku mi chýba jeden proteín.", use_llm=False)
    assert TEMPLATES["missing_item"] in result.text
    assert "objednávky" not in result.text


def test_missing_item_is_never_generated(monkeypatch, email, subject):
    force(monkeypatch, Category.COMPLAINT, "missing_item")
    monkeypatch.setattr(responder, "settings", Settings(LLM_BASE_URL="http://fake", LLM_MODEL="fake"))

    def no_generation(*args):
        raise AssertionError("generate_body must not be called for missing_item")

    monkeypatch.setattr(responder, "generate_body", no_generation)
    result = respond(subject(13), email(13))
    assert result.reply_source == "template"
    assert TEMPLATES["missing_item_order"].format(order="59643") in result.text


@pytest.mark.parametrize("kind", ["damaged", None])  # None = rules-only
def test_other_complaints_keep_the_complaint_flow(monkeypatch, email, subject, kind):
    force(monkeypatch, Category.COMPLAINT, kind)
    result = respond(subject(24), email(24), use_llm=False)
    assert result.kind == "customer_reply"
    assert RETURN_ADDRESS in result.text and "„Reklamácia“" in result.text and "45728" in result.text
    assert result.agent_note is None
    assert "Mrzí nás" in result.text  # something went wrong: the template keeps the regret sentence


def test_process_question_has_no_regret_sentence(monkeypatch):
    force(monkeypatch, Category.COMPLAINT, "process_question")
    result = respond("", "Ako sa podáva reklamácia? Objednávka 45728.", use_llm=False)
    assert TEMPLATES["complaint_process"].format(order="číslo objednávky 45728") in result.text
    assert "Mrzí" not in result.text


def test_chatbot_prints_system_message_for_archived_spam(monkeypatch, email, subject):
    force(monkeypatch, Category.NON_CUSTOMER, "spam_or_scam")
    assert chatbot.format_result(respond(subject(SPAM_ID), email(SPAM_ID))).startswith("[SYSTÉMOVÁ SPRÁVA] ")
    force(monkeypatch, Category.NON_CUSTOMER, "partnership")
    assert chatbot.format_result(respond(subject(SPAM_ID), email(SPAM_ID))).startswith("[SPRÁVA PRE CC AGENTA] ")


# --- AI note (chatbot output only) -----------------------------------------------

def test_ai_note_under_an_agent_message(monkeypatch, email, subject):
    force(monkeypatch, Category.NON_CUSTOMER, "partnership")  # Classified(..., "llm", "forced")
    result = respond(subject(SPAM_ID), email(SPAM_ID))
    out = chatbot.format_result(result)
    assert out == f"[SPRÁVA PRE CC AGENTA] {result.text}\nAI note: forced"
    assert "forced" not in result.text and result.agent_note is None  # never part of the decision output


def test_ai_note_under_the_agent_line_of_a_customer_reply(monkeypatch, email, subject):
    force(monkeypatch, Category.COMPLAINT, "missing_item")
    result = respond(subject(13), email(13))
    assert result.agent_note == "missing item - check the shipment"
    assert chatbot.format_result(result).endswith("[SPRÁVA PRE CC AGENTA] reason: missing item - check the shipment"
                                                  " | category: complaint | order: 59643\nAI note: forced")


def test_reply_source_only_with_debug(monkeypatch, email, subject):
    force(monkeypatch, Category.COMPLAINT, "missing_item")
    result = respond(subject(13), email(13))
    result.validator_reasons = ["contains:Ahoj"]
    plain, debug = chatbot.format_result(result), chatbot.format_result(result, debug=True)
    assert "reply_source" not in plain and "rejected" not in plain
    assert "reply_source: template (rejected: contains:Ahoj)" in debug
    for out in (plain, debug):  # the agent line and the AI note are for the CC agent: always shown
        assert "[SPRÁVA PRE CC AGENTA] reason: missing item - check the shipment" in out
        assert out.endswith("\nAI note: forced")


def test_no_ai_note_without_an_agent_line(monkeypatch, email, subject):
    force(monkeypatch, Category.COMPLAINT, "damaged")
    result = respond(subject(24), email(24), use_llm=False)  # complaint instructions, no agent_note
    assert result.agent_note is None
    assert "AI note" not in chatbot.format_result(result)


def test_no_ai_note_from_rules(monkeypatch, email, subject):
    # The real classify(): rules-only and an LLM failure both end in the keyword rules.
    assert respond(subject(SPAM_ID), email(SPAM_ID), use_llm=False).ai_note is None
    monkeypatch.setattr(responder, "classify", lambda *args: Classified(None, "rules", "rules: no keyword matched",
                                                                         llm_error="llm_unavailable: x"))
    assert respond(subject(SPAM_ID), email(SPAM_ID)).ai_note is None


def test_no_ai_note_with_a_category_override(monkeypatch, email, subject):
    monkeypatch.setattr(responder, "classify", lambda *args: pytest.fail("classify() ran"))
    result = respond(subject(SPAM_ID), email(SPAM_ID), category=Category.NON_CUSTOMER, kind="partnership")
    assert result.ai_note is None
    assert "AI note" not in chatbot.format_result(result)


def test_ai_note_on_an_unclassified_llm_result(monkeypatch, email, subject):
    monkeypatch.setattr(responder, "classify", lambda *args: Classified(None, "llm", "two intents"))
    result = respond(subject(SPAM_ID), email(SPAM_ID))
    assert result.kind == "agent_message" and result.ai_note == "two intents"


# --- angry by the LLM, gibberish -----------------------------------------------------

S034 = (  # stress email: angry without CAPS or "!!", the regex misses it
    "Ste úplne neschopní, toto je naposledy čo u vás nakupujem. Tovar mi prišiel poškodený a nikto mi "
    "neodpisuje. obj. 64285"
)


def test_llm_angry_adds_the_calming_phrase(monkeypatch):
    monkeypatch.setattr(
        responder, "classify",
        lambda *args: Classified(Category.COMPLAINT, "llm", "forced", kind="damaged", angry=True),
    )
    result = respond("", S034, use_llm=True, generate=False)
    assert result.text.startswith(f"{TEMPLATES['greeting']}\n\n{TEMPLATES['calming']}\n\n")


def test_rules_only_keeps_the_regex_angry_flag(email, subject):
    result = respond("", S034, use_llm=False)  # the real keyword classifier, no LLM angry label
    assert result.kind == "customer_reply"
    assert TEMPLATES["calming"] not in result.text


def test_angry_override_for_csv_labels():
    result = respond("", S034, category=Category.COMPLAINT, kind="damaged", angry=True, generate=False)
    assert TEMPLATES["calming"] in result.text


@pytest.mark.parametrize("text", ["asdf", "💪"])
def test_gibberish_with_kind_other_goes_to_a_human(monkeypatch, text):
    force(monkeypatch, Category.NON_CUSTOMER, "other")
    result = respond("", text)
    assert (result.kind, result.needs_human) == ("agent_message", True)


def test_classifier_prompt_has_angry_and_gibberish_rules():
    from src.classifier import PROMPT_VERSION, SYSTEM_PROMPT
    from src.schemas import ANGRY_DEFINITION

    assert PROMPT_VERSION == "classify-v5"
    assert f"angry: {ANGRY_DEFINITION}" in SYSTEM_PROMPT
    assert "mild disappointment or a polite complaint is NOT angry" in ANGRY_DEFINITION
    assert "Gibberish, a single emoji or an empty email is always other" in SYSTEM_PROMPT


def test_classification_angry_defaults_to_false():
    assert Classification(category=Category.ORDER_STATUS, language="sk", reason="x").angry is False


# --- health flag from the LLM (same pattern as angry) ----------------------------

CREATINE = "Koľko kreatínu mám brať pri tréningu 4x týždenne?"  # dosing, but no health regex word


def test_creatine_dosing_is_missed_by_the_regex():
    assert health_flag(CREATINE) is False


def test_llm_health_gives_the_health_template_and_agent_note(monkeypatch):
    monkeypatch.setattr(
        responder, "classify",
        lambda *args: Classified(Category.PRODUCT_QUESTION, "llm", "forced", health=True),
    )
    result = respond("", CREATINE)
    assert (result.kind, result.reply_source, result.needs_human) == ("customer_reply", "template", True)
    assert result.text == "\n\n".join(
        [TEMPLATES["greeting"], TEMPLATES["health_reply"], TEMPLATES["signature"]]
    )
    assert result.agent_note == responder.HEALTH_NOTE


def test_rules_only_keeps_the_regex_health_flag():
    result = respond("", CREATINE, use_llm=False)  # no keyword matches: unclassified, as before
    assert (result.kind, result.category) == ("agent_message", None)
    assert TEMPLATES["health_reply"] not in result.text and "health" not in result.reason


def test_health_override_for_csv_labels():
    result = respond("", CREATINE, category=Category.PRODUCT_QUESTION, health=True)
    assert result.agent_note == responder.HEALTH_NOTE


def test_classifier_prompt_has_the_health_rule():
    from src.classifier import SYSTEM_PROMPT
    from src.schemas import HEALTH_DEFINITION

    assert f"health: {HEALTH_DEFINITION}" in SYSTEM_PROMPT
    assert "allergies to clothing or materials are NOT health" in HEALTH_DEFINITION


def test_classification_health_defaults_to_false():
    assert Classification(category=Category.ORDER_STATUS, language="sk", reason="x").health is False


# --- legal by the LLM ------------------------------------------------------------------

ADVOKAT = "Ak to nevyriešite, pošlem na vás advokáta."  # no keyword from the assignment
CANCEL = "Zrušte objednávku 45892."


@pytest.fixture
def cancel_calls(monkeypatch):
    calls: list[str] = []

    def fake_cancel(order_number: str) -> CancelResult:
        calls.append(order_number)
        return CancelResult(outcome="cancelled", refund_amount=45.99, message="ok")

    monkeypatch.setattr(responder, "cancel_order", fake_cancel)
    return calls


@pytest.mark.parametrize(
    "text, category, kind",
    [(ADVOKAT, Category.COMPLAINT, "damaged"), (CANCEL, Category.ORDER_CANCELLATION, None)],
)
def test_llm_legal_escalates_without_reply(monkeypatch, cancel_calls, text, category, kind):
    monkeypatch.setattr(
        responder, "classify", lambda *args: Classified(category, "llm", "forced", kind=kind, legal=True)
    )
    result = respond("", text, generate=False)
    assert (result.kind, result.category) == ("agent_message", None)
    assert result.reason.startswith("ESCALATION (legal, LLM)")
    assert cancel_calls == []


def test_rules_only_has_no_llm_legal_signal(cancel_calls):
    advokat = respond("", ADVOKAT, use_llm=False)
    assert "legal" not in advokat.reason
    cancel = respond("", CANCEL, use_llm=False)
    assert cancel.kind == "customer_reply" and cancel_calls == ["45892"]


def test_keyword_legal_escalates_before_the_llm(monkeypatch, cancel_calls):
    monkeypatch.setattr(responder, "classify", lambda *args: pytest.fail("classify() ran"))
    result = respond("", "Zrušte objednávku 45892, inak sa uvidíme na súde.")
    assert result.reason == "ESCALATION (legal)"
    assert cancel_calls == []


def test_classifier_prompt_has_the_legal_rule():
    from src.classifier import SYSTEM_PROMPT
    from src.schemas import LEGAL_DEFINITION

    assert f"legal: {LEGAL_DEFINITION}" in SYSTEM_PROMPT
    assert Classification(category=Category.ORDER_STATUS, language="sk", reason="x").legal is False
