"""Grounded reply generation: the LLM is patched, nothing calls the network."""

import sys

import pytest

import chatbot
import src.generator as generator
import src.responder as responder
from src.classifier import Classified
from src.config import Settings
from src.generator import GeneratedBody, generate_body
from src.llm import LLMResult
from src.orders_api import CancelResult
from src.reply_validator import RETURN_ADDRESS
from src.responder import TEMPLATES, respond
from src.taxonomy import Category
from tests.conftest import EMAILS_PATH

LLM_ON = Settings(LLM_BASE_URL="http://fake", LLM_MODEL="fake")
ORDER = "59643"  # email 13: one BCAA package is missing
GOOD_COMPLAINT = (
    "Mrzí ma, že ti chýba jedno balenie. Reklamáciu vybavíš tak, že tovar pošleš na adresu "
    f"{RETURN_ADDRESS} a na balík napíšeš „Reklamácia“ a číslo objednávky {ORDER}."
)
BAD = "Ahoj, pošlite nám to hneď."  # greeting, formal "pošlite", promise "hneď", too short
COMPLAINT_TEMPLATE = TEMPLATES["complaint_instructions"].format(order=f"číslo objednávky {ORDER}")


class FakeLLM:
    """Returns the queued bodies (or LLM errors) in order and records every call."""

    def __init__(self, *replies: str | LLMResult):
        self.replies = list(replies)
        self.calls: list[tuple[str, str]] = []
        self.models: list[str | None] = []

    def __call__(self, system, user, schema, *args, model=None):
        self.calls.append((system, user))
        self.models.append(model)
        reply = self.replies.pop(0)
        if isinstance(reply, LLMResult):
            return reply
        return LLMResult(data=GeneratedBody(body_sk=reply), attempts=1)


@pytest.fixture
def fake_llm(monkeypatch):
    """fake_llm(*replies) -> FakeLLM patched into the generator."""
    def install(*replies):
        fake = FakeLLM(*replies)
        monkeypatch.setattr(generator, "chat_json", fake)
        return fake
    return install


@pytest.fixture
def llm_on(monkeypatch):
    monkeypatch.setattr(responder, "settings", LLM_ON)


def force_category(monkeypatch, category: Category):
    monkeypatch.setattr(responder, "classify", lambda *args: Classified(category, "llm", "forced"))


def complaint(email_text: str):
    return generate_body(email_text, "complaint", [], [ORDER], None, COMPLAINT_TEMPLATE)


# --- generate_body -----------------------------------------------------------

def test_good_body_is_generated(fake_llm, email):
    fake = fake_llm(GOOD_COMPLAINT)
    result = complaint(email(13))
    assert (result.used, result.body, result.attempts, result.reasons) == ("generated", GOOD_COMPLAINT, 1, [])
    system, user = fake.calls[0]
    assert COMPLAINT_TEMPLATE in system
    assert user.startswith("<email>") and email(13) in user


def test_prompt_has_the_five_examples(fake_llm, email):
    fake = fake_llm(GOOD_COMPLAINT)
    complaint(email(13))
    system = fake.calls[0][0]
    assert generator.EXAMPLES in system
    assert system.count("\nEmail: ") == 5 and system.count("\nBody: ") == 5
    assert system.index(generator.EXAMPLES) < system.index("Action decided by the system")


def test_example_order_numbers_are_not_in_the_dataset():
    text = EMAILS_PATH.read_text(encoding="utf-8")
    for number in ("50123", "50777", "50888"):
        assert number in generator.EXAMPLES and number not in text


@pytest.mark.parametrize(
    "generation_model, expected", [("", "classify-model"), ("gen-model", "gen-model")]
)
def test_generation_model_setting(monkeypatch, fake_llm, email, generation_model, expected):
    monkeypatch.setattr(
        generator, "settings", Settings(LLM_MODEL="classify-model", LLM_GENERATION_MODEL=generation_model)
    )
    fake = fake_llm(GOOD_COMPLAINT)
    complaint(email(13))
    assert fake.models == [expected]


def test_bad_then_good_retries_with_reasons(fake_llm, email):
    fake = fake_llm(BAD, GOOD_COMPLAINT)
    result = complaint(email(13))
    assert (result.used, result.body, result.attempts) == ("generated", GOOD_COMPLAINT, 2)
    assert "contains:Ahoj" in result.reasons  # the rejected first attempt stays visible
    assert "contains:Ahoj" in fake.calls[1][0]  # the retry gets the reasons as feedback
    assert "contains:Ahoj" not in fake.calls[0][0]


def test_bad_twice_falls_back_to_template(fake_llm, email):
    fake = fake_llm(BAD, BAD)
    result = complaint(email(13))
    assert (result.used, result.body, result.attempts) == ("template", None, 2)
    assert "formal_address:pošlite" in result.reasons and "promise:hned" in result.reasons
    assert len(fake.calls) == 2


def test_llm_error_falls_back_to_template(fake_llm, email):
    fake = fake_llm(LLMResult(error="llm_unavailable: APITimeoutError", attempts=1))
    result = complaint(email(13))
    assert (result.used, result.body, result.attempts) == ("template", None, 1)
    assert result.reasons == ["llm_error: llm_unavailable: APITimeoutError"]
    assert len(fake.calls) == 1  # chat_json already retried; no second generation


# --- respond -----------------------------------------------------------------

def test_respond_uses_generated_body(monkeypatch, fake_llm, llm_on, email, subject):
    fake_llm(GOOD_COMPLAINT)
    force_category(monkeypatch, Category.COMPLAINT)
    result = respond(subject(13), email(13))
    assert result.reply_source == "generated"
    assert result.text == "\n\n".join([TEMPLATES["greeting"], GOOD_COMPLAINT, TEMPLATES["signature"]])


def test_category_override_skips_classify_and_records_generation(
    monkeypatch, fake_llm, llm_on, email, subject
):
    def no_classify(*args):
        raise AssertionError("classify() must not run with a category override")

    monkeypatch.setattr(responder, "classify", no_classify)
    fake_llm(GOOD_COMPLAINT)
    result = respond(subject(13), email(13), category=Category.COMPLAINT, kind="damaged")
    gen = result.generation
    assert gen is not None
    assert (result.reply_source, gen.action, gen.attempts) == ("generated", "complaint", 1)
    assert (gen.template, gen.generated) == (COMPLAINT_TEMPLATE, GOOD_COMPLAINT)


def test_kind_override_routes_missing_item(monkeypatch, llm_on, email, subject):
    monkeypatch.setattr(responder, "classify", lambda *args: pytest.fail("classify() ran"))
    result = respond(subject(13), email(13), category=Category.COMPLAINT, kind="missing_item")
    assert (result.reason, result.generation) == ("missing item", None)  # fixed template, no LLM


def test_generated_colleague_promise_reaches_the_agent(monkeypatch, fake_llm, llm_on, email, subject):
    with_colleague = GOOD_COMPLAINT + " S chýbajúcim balením ti pomôže kolega."
    fake_llm(with_colleague)
    force_category(monkeypatch, Category.COMPLAINT)
    result = respond(subject(13), email(13))
    assert (result.kind, result.reply_source) == ("customer_reply", "generated")
    assert with_colleague in result.text
    assert result.agent_note == responder.COLLEAGUE_NOTE


def test_generated_body_without_colleague_has_no_agent_note(monkeypatch, fake_llm, llm_on, email, subject):
    fake_llm(GOOD_COMPLAINT)
    force_category(monkeypatch, Category.COMPLAINT)
    assert respond(subject(13), email(13)).agent_note is None


def test_respond_template_after_two_bad_bodies(monkeypatch, fake_llm, llm_on, email, subject):
    fake_llm(BAD, BAD)
    force_category(monkeypatch, Category.COMPLAINT)
    result = respond(subject(13), email(13))
    assert result.reply_source == "template"
    assert COMPLAINT_TEMPLATE in result.text and BAD not in result.text
    assert "contains:Ahoj" in result.validator_reasons
    assert result.agent_note == responder.FALLBACK_NOTE  # the agent checks for unanswered questions
    assert responder.FALLBACK_NOTE not in result.text
    # The customer is told the same: the sentence sits right before the signature.
    assert result.text.split("\n\n")[-2:] == [TEMPLATES["fallback_colleague"], TEMPLATES["signature"]]


def test_no_fallback_sentence_in_a_normal_reply(monkeypatch, fake_llm, llm_on, email, subject):
    fake_llm(GOOD_COMPLAINT)
    force_category(monkeypatch, Category.COMPLAINT)
    result = respond(subject(13), email(13))
    assert result.reply_source == "generated"
    assert TEMPLATES["fallback_colleague"] not in result.text
    no_gen = respond(subject(13), email(13), generate=False)  # plain template, no generation tried
    assert TEMPLATES["fallback_colleague"] not in no_gen.text


def test_llm_error_is_not_a_fallback(monkeypatch, fake_llm, llm_on, email, subject):
    fake_llm(LLMResult(error="llm_unavailable: APIConnectionError", attempts=1))
    force_category(monkeypatch, Category.COMPLAINT)
    result = respond(subject(13), email(13))
    assert result.reply_source == "template"
    assert result.agent_note is None


def test_angry_customer_gets_calming_phrase_from_code(monkeypatch, fake_llm, llm_on):
    fake = fake_llm(GOOD_COMPLAINT)
    force_category(monkeypatch, Category.COMPLAINT)
    result = respond("", f"PRIŠLO MI LEN JEDNO BALENIE BCAA!!! OBJEDNÁVKA {ORDER}")
    assert result.reply_source == "generated"
    assert result.text.split("\n\n")[:3] == [TEMPLATES["greeting"], TEMPLATES["calming"], GOOD_COMPLAINT]
    system = fake.calls[0][0]
    assert f"The reply already starts with: '{TEMPLATES['calming']}'." in system
    assert "Do not add any more empathy or apology." in system


def test_calming_phrase_copied_by_the_model_appears_once(monkeypatch, fake_llm, llm_on, email):
    # The exact body gemini returned for id 270 (angry expired protein bar).
    rest = (
        "Mrzí nás, že s proteínovou tyčinkou z objednávky 92157 nie je všetko v poriadku. Reklamáciu vybavíš "
        f"takto: tovar pošli na adresu {RETURN_ADDRESS} a na balík napíš „Reklamácia“ a číslo objednávky 92157."
    )
    fake_llm(f"{TEMPLATES['calming']} {rest}")
    force_category(monkeypatch, Category.COMPLAINT)
    result = respond("", email(270))
    assert result.reply_source == "generated"
    assert result.text.count(TEMPLATES["calming"]) == 1
    assert result.text.split("\n\n")[:3] == [TEMPLATES["greeting"], TEMPLATES["calming"], rest]


def test_objednavki_typo_is_fixed_before_validation(monkeypatch, fake_llm, llm_on, email):
    # The exact body gemini returned for id 270 on the rerun, plus a capitalized copy of the typo.
    typo = (
        "Mrzí nás, že proteínová tyčinka z objednávki 92157 po exspirácii nie je v poriadku. Reklamáciu vybavíš "
        f"takto: tovar pošli na adresu {RETURN_ADDRESS} a na balík napíš „Reklamácia“ a číslo objednávky 92157."
    )
    fake_llm(typo + " Objednávki")
    force_category(monkeypatch, Category.COMPLAINT)
    result = respond("", email(270))
    assert result.reply_source == "generated"
    assert "objednávki" not in result.text.lower()
    assert typo.replace("objednávki", "objednávky") + " Objednávky" in result.text


@pytest.mark.parametrize("health", [True, False])
def test_health_line_only_with_the_health_flag(fake_llm, email, health):
    fake = fake_llm(GOOD_COMPLAINT)
    generate_body(email(13), "complaint", [], [ORDER], None, COMPLAINT_TEMPLATE, health=health)
    assert (generator.HEALTH in fake.calls[0][0]) is health
    assert generator.PROMPT_VERSION == "reply-gen-v11"


def test_return_with_a_hidden_dosing_question_passes_the_health_flag(monkeypatch, fake_llm, llm_on):
    # Stress S048: return + "koľko odmeriek kreatínu denne"
    text = ("Ahoj, chcem vrátiť BCAA z objednávky 64285, lebo mi nechutí. A mimochodom, koľko odmeriek "
            "kreatínu denne by som mal brať?")
    body = (f"BCAA z objednávky 64285 nám môžeš vrátiť: pošli ho na adresu {RETURN_ADDRESS} a na balík "
            "napíš „Vratka“ a číslo objednávky 64285.")
    fake = fake_llm(body)
    force_category(monkeypatch, Category.RETURN_REFUND)
    result = respond("", text)
    assert generator.HEALTH in fake.calls[0][0]
    assert result.text.split("\n\n")[1:3] == [body, TEMPLATES["health_note"]]


def test_calm_customer_prompt_has_no_calming_phrase(monkeypatch, fake_llm, llm_on, email, subject):
    fake = fake_llm(GOOD_COMPLAINT)
    force_category(monkeypatch, Category.COMPLAINT)
    respond(subject(13), email(13))
    system = fake.calls[0][0]
    assert generator.CALM in system
    assert TEMPLATES["calming"] not in system and "empathy" not in system


@pytest.mark.parametrize("use_llm, generate", [(False, True), (True, False)])
def test_rules_only_and_no_generate_never_call_the_llm(
    monkeypatch, fake_llm, llm_on, email, subject, use_llm, generate
):
    fake = fake_llm()
    force_category(monkeypatch, Category.COMPLAINT)
    result = respond(subject(13), email(13), use_llm=use_llm, generate=generate)
    assert result.reply_source == "template"
    assert COMPLAINT_TEMPLATE in result.text
    assert fake.calls == []


def test_llm_not_configured_never_calls_the_llm(monkeypatch, fake_llm, email, subject):
    fake = fake_llm()  # responder.settings is empty (conftest)
    force_category(monkeypatch, Category.COMPLAINT)
    assert respond(subject(13), email(13)).reply_source == "template"
    assert fake.calls == []


@pytest.mark.parametrize("email_id", [2, 125, 253])  # gluten, BCAA dosing, hoodie material allergy
def test_health_reply_is_template_only(monkeypatch, fake_llm, llm_on, email, subject, email_id):
    fake = fake_llm()
    monkeypatch.setattr(responder, "generate_body", lambda *args: pytest.fail("generator ran"))
    force_category(monkeypatch, Category.PRODUCT_QUESTION)
    result = respond(subject(email_id), email(email_id))
    assert (result.kind, result.reply_source, result.generation) == ("customer_reply", "template", None)
    assert result.text == "\n\n".join(
        [TEMPLATES["greeting"], TEMPLATES["health_reply"], TEMPLATES["signature"]]
    )
    assert result.agent_note == responder.HEALTH_NOTE
    assert fake.calls == []


def test_legal_email_is_never_generated(fake_llm, llm_on):
    fake = fake_llm()
    result = respond("", f"Chýba mi tovar z objednávky {ORDER}, inak idem na súd.")
    assert result.kind == "agent_message" and result.reply_source is None
    assert fake.calls == []


def test_chatbot_no_generate_flag(monkeypatch, capsys, fake_llm, llm_on, email):
    fake = fake_llm()
    force_category(monkeypatch, Category.COMPLAINT)
    monkeypatch.setattr(chatbot, "settings", LLM_ON)
    monkeypatch.setattr(sys, "argv", ["chatbot.py", "--text", email(13), "--no-generate", "--debug"])
    chatbot.main()
    assert "reply_source: template" in capsys.readouterr().out
    assert fake.calls == []


# --- cancellation: facts from cancelled_body ---------------------------------

CANCEL_EMAIL = "Prosím, zruš moju objednávku 45892."
CANCELLED_WITH_AMOUNT = "Hotovo, tvoju objednávku 45892 sme zrušili. Vrátime ti 45,99 €."


@pytest.fixture
def cancelled(monkeypatch, llm_on):
    """cancelled(previous_status): the orders API reports a successful cancellation."""
    def install(previous_status: str = "processing"):
        monkeypatch.setattr(
            responder, "cancel_order",
            lambda order: CancelResult(
                outcome="cancelled", previous_status=previous_status, refund_amount=45.99, message="ok"
            ),
        )
        force_category(monkeypatch, Category.ORDER_CANCELLATION)
    return install


def test_cancelled_amount_facts_reach_the_validator(cancelled, fake_llm):
    cancelled()
    fake = fake_llm(CANCELLED_WITH_AMOUNT)
    result = respond("", CANCEL_EMAIL)
    assert result.reply_source == "generated"
    assert CANCELLED_WITH_AMOUNT in result.text
    assert "- 45,99\n- €" in fake.calls[0][0]


def test_cancelled_body_without_amount_falls_back(cancelled, fake_llm):
    cancelled()
    no_amount = "Hotovo, tvoju objednávku 45892 sme zrušili, peniaze sa ti vrátia na účet."
    fake_llm(no_amount, no_amount)
    result = respond("", CANCEL_EMAIL)
    assert result.reply_source == "template"
    assert "missing:amount" in result.validator_reasons and "missing:€" in result.validator_reasons
    assert TEMPLATES["cancelled"].format(order="45892", amount="45,99") in result.text


def test_pending_payment_amount_is_rejected(cancelled, fake_llm):
    cancelled("pending_payment")  # nothing was paid: facts are [] and no amount may be promised
    fake_llm(CANCELLED_WITH_AMOUNT, CANCELLED_WITH_AMOUNT)
    result = respond("", CANCEL_EMAIL)
    assert result.reply_source == "template"
    assert "invented_number:45.99" in result.validator_reasons and "promise:€" in result.validator_reasons
    assert TEMPLATES["cancelled_no_amount"].format(order="45892") in result.text


def test_cancel_without_number_is_template_only(monkeypatch, fake_llm, llm_on, email, subject):
    fake = fake_llm()
    force_category(monkeypatch, Category.ORDER_CANCELLATION)
    result = respond(subject(68), email(68))
    assert (result.kind, result.reply_source, result.generation) == ("customer_reply", "template", None)
    assert result.text == "\n\n".join(
        [TEMPLATES["greeting"], TEMPLATES["ask_order_number"], TEMPLATES["signature"]]
    )
    assert result.agent_note == responder.NO_ORDER_NUMBER_NOTE
    assert result.needs_human is True
    assert fake.calls == []
