import pytest

from src.faq import load_faq
from src.reply_validator import RETURN_ADDRESS, _alphabet, validate_body
from src.orders_api import STATUS_SK
from src.responder import DONE_STATE_SK, TEMPLATES

ORDER = "45892"
STATUS = "Objednávka bola odoslaná"
# refund_time answer from src/faq.yaml
FAQ_FACT = (
    "Peniaze ti vrátime najneskôr do 14 dní, môžeme ich však pozdržať, kým k nám vrátený tovar nedorazí."
)
EMAIL = "Dobrý deň, chcel by som vrátiť proteín, ktorý mi nesedí. Ako mám postupovať?"

GOOD = {
    "return": (
        f"Tovar nám môžeš vrátiť: pošli ho na adresu {RETURN_ADDRESS} "
        f"a na balík napíš „Vratka“ a číslo objednávky {ORDER}.",
        [], [ORDER],
    ),
    "complaint": (
        f"Mrzí ma to. Tovar pošli na adresu {RETURN_ADDRESS} "
        f"a na balík napíš „Reklamácia“ a číslo objednávky {ORDER}.",
        [], [ORDER],
    ),
    "cancelled": (f"Hotovo, tvoju objednávku {ORDER} sme práve zrušili.", [], [ORDER]),
    "not_cancellable": (
        f"Objednávku {ORDER} už zrušiť nevieme. Aktuálny stav: {STATUS}. Po doručení ju môžeš "
        f"vrátiť na adresu {RETURN_ADDRESS}, na balík napíš „Vratka“.",
        [STATUS], [ORDER],
    ),
    "health": (
        "S touto otázkou ti najlepšie poradí výživový poradca alebo lekár, my ti radiť nevieme.",
        [], [],
    ),
    "faq": (
        "Peniaze dostaneš späť najneskôr do 14 dní, ale môžeme počkať, kým vrátený tovar dorazí k nám.",
        [FAQ_FACT], [],
    ),
}


def check(action: str, body: str | None = None, facts=None, orders=None, email: str = EMAIL) -> list[str]:
    good_body, good_facts, good_orders = GOOD[action]
    return validate_body(
        good_body if body is None else body,
        action,
        good_facts if facts is None else facts,
        good_orders if orders is None else orders,
        email,
    )


@pytest.mark.parametrize("action", list(GOOD))
def test_good_body_passes(action):
    assert check(action) == []


# --- formal address ---------------------------------------------------------

def test_formal_imperative():
    body = GOOD["return"][0].replace("pošli ho", "pošlite ho")
    assert check("return", body) == ["formal_address:pošlite"]


def test_formal_pronoun_without_diacritics():
    body = GOOD["cancelled"][0] + " Dakujeme vam."
    assert check("cancelled", body) == ["formal_address:vám"]


def test_formal_word_inside_another_word_is_fine():
    body = GOOD["cancelled"][0] + " Vyriešili sme to."  # "vy" only as a whole word
    assert check("cancelled", body) == []


# --- required parts ----------------------------------------------------------

def test_return_missing_address():
    body = GOOD["return"][0].replace(RETURN_ADDRESS, "E-shop, Hlavná 1, Košice")
    assert check("return", body) == ["missing:address"]


def test_return_missing_vratka():
    body = GOOD["return"][0].replace("Vratka", "Vrátenie")
    assert check("return", body) == ["missing:Vratka"]


def test_return_missing_order_number():
    body = GOOD["return"][0].replace(f" {ORDER}", " objednávky")
    assert check("return", body) == [f"missing:order:{ORDER}"]


def test_return_order_not_required_with_two_numbers():
    body = GOOD["return"][0].replace(f" {ORDER}", " objednávky")
    assert check("return", body, orders=[ORDER, "67234"]) == []


def test_complaint_missing_reklamacia():
    body = GOOD["complaint"][0].replace("Reklamácia", "Vratka")
    assert check("complaint", body) == ["missing:Reklamácia"]


def test_complaint_missing_address():
    body = GOOD["complaint"][0].replace("040 01 Košice", "Košice")
    assert check("complaint", body) == ["missing:address"]


def test_complaint_missing_order_number():
    body = GOOD["complaint"][0].replace(f" {ORDER}", " objednávky")
    assert check("complaint", body) == [f"missing:order:{ORDER}"]


def test_cancelled_refund_amount_from_facts():
    body = f"Hotovo, objednávku {ORDER} sme zrušili. Vrátime ti 45,99 €."
    assert check("cancelled", body, facts=["45,99", "€"]) == []
    other = body.replace("45,99", "50,00")
    assert check("cancelled", other, facts=["45,99", "€"]) == ["missing:amount", "invented_number:50.00"]
    # no facts -> neither the amount nor the currency is allowed
    assert check("cancelled", body) == ["invented_number:45.99", "promise:€"]


def test_cancelled_missing_amount():
    body = f"Hotovo, objednávku {ORDER} sme zrušili. Peniaze ti vrátime v €."
    assert check("cancelled", body, facts=["45,99", "€"]) == ["missing:amount"]


def test_cancelled_missing_euro_sign():
    body = f"Hotovo, objednávku {ORDER} sme zrušili. Vrátime ti 45,99."
    assert check("cancelled", body, facts=["45,99", "€"]) == ["missing:€"]


def test_cancelled_without_amount_facts_requires_no_amount():
    body = f"Hotovo, tvoju objednávku {ORDER} sme práve zrušili."
    reasons = check("cancelled", body, facts=[])
    assert "missing:amount" not in reasons and "missing:€" not in reasons


def test_cancelled_missing_zrus():
    body = f"Hotovo, tvoju objednávku {ORDER} sme práve vybavili podľa tvojho želania."
    assert check("cancelled", body) == ["missing:zruš"]


def test_cancelled_missing_order_number():
    body = "Hotovo, tvoju objednávku sme práve zrušili, ako si chcel."
    assert check("cancelled", body) == [f"missing:order:{ORDER}"]


def test_not_cancellable_missing_status():
    body = GOOD["not_cancellable"][0].replace(STATUS, "je na ceste")
    assert check("not_cancellable", body) == ["missing:status"]


def test_not_cancellable_status_meaning_is_enough():
    body = (
        f"Objednávku {ORDER} už zrušiť nevieme, lebo už bola odoslaná. Keď príde, pošli ju na adresu "
        f"{RETURN_ADDRESS} a na balík napíš „Vratka“."
    )
    assert check("not_cancellable", body) == []


def test_not_cancellable_wrong_status_meaning():
    body = GOOD["not_cancellable"][0].replace(STATUS, "Objednávka bola doručená")
    assert check("not_cancellable", body) == ["missing:status"]


def test_not_cancellable_unknown_status_fact_is_missing():
    assert check("not_cancellable", facts=["Objednávka je v preprave"]) == ["missing:status"]


@pytest.mark.parametrize("status", ["sent", "delivered", "received"])
def test_not_cancellable_templates_pass(status):
    if status == "sent":
        body = TEMPLATES["not_cancellable_sent"].format(order=ORDER)
    else:
        body = TEMPLATES["not_cancellable"].format(order=ORDER, state=DONE_STATE_SK[status])
    assert validate_body(body, "not_cancellable", [STATUS_SK[status].text_sk], [ORDER], EMAIL) == []


def test_not_cancellable_missing_address_and_vratka():
    body = GOOD["not_cancellable"][0].replace(RETURN_ADDRESS, "náš sklad").replace("Vratka", "Vrátenie")
    assert check("not_cancellable", body) == ["missing:address", "missing:Vratka"]


def test_health_nutrition_advisor_alone_passes():
    body = "S touto otázkou ti najlepšie poradí výživový poradca, my ti radiť nevieme."
    assert check("health", body) == []


def test_health_doctor_alone_passes():
    body = "S touto otázkou ti najlepšie poradí tvoj lekár, my ti radiť nevieme, prepáč."
    assert check("health", body) == []


def test_health_missing_both_referrals():
    body = "S touto otázkou ti radiť nevieme, prepáč. Odpovie ti náš kolega."
    assert check("health", body) == ["missing:výživov|lekár"]


def test_faq_missing_number():
    body = "Peniaze dostaneš späť čo najskôr, ale môžeme počkať, kým vrátený tovar dorazí k nám."
    assert check("faq", body) == ["missing:number:14"]


def test_unknown_action():
    assert "unknown_action:refund" in validate_body(GOOD["faq"][0], "refund", [FAQ_FACT], [], EMAIL)


# --- invented facts ----------------------------------------------------------

def test_invented_number():
    body = GOOD["faq"][0].replace("14 dní", "14 dní, najčastejšie do 30 dní")
    assert check("faq", body) == ["invented_number:30"]


def test_decimal_comma_and_dot_are_the_same_number():
    facts = ["Doprava stojí 2,99 €."]
    body = "Doprava ťa vyjde na 2.99 €, viac za ňu neplatíš, to ti potvrdzujem."
    assert validate_body(body, "faq", facts, [], EMAIL) == []


def test_invented_url():
    body = GOOD["faq"][0] + " Viac nájdeš na eshop.example/vratky."
    assert check("faq", body) == ["invented_url:eshop.example/vratky"]


def test_url_from_facts_is_allowed():
    facts = [FAQ_FACT + " Podrobnosti: https://eshop.example/content/najcastejsie-otazky"]
    body = GOOD["faq"][0] + " Podrobnosti: https://eshop.example/content/najcastejsie-otazky."
    assert check("faq", body, facts=facts) == []


# --- promise words -----------------------------------------------------------

@pytest.mark.parametrize(
    "sentence, stem",
    [
        # certainty
        ("Garantujeme ti spokojnosť.", "garant"),
        ("Určite to vyriešime.", "urcite"),
        # speed
        ("Peniaze pošleme hneď.", "hned"),
        ("Vybavíme to okamžite.", "okamzit"),
        ("Peniaze pošleme ihneď.", "ihned"),
        ("Peniaze ti čoskoro vrátime.", "coskoro"),
        ("Vybavíme to rýchlo.", "rychlo"),
        ("Ozveme sa v najbližších  dňoch.", "v najblizsich dnoch"),
        ("Balík dostaneš do zajtra.", "do zajtra"),
        # full amount
        ("Vrátime ti celú sumu.", "celu sum"),
        ("Dostaneš plnú  sumu.", "plnu sum"),
        ("Dostaneš celé peniaze.", "cele peniaze"),
        # compensation and free things
        ("Pošleme ti kompenzáciu.", "kompenz"),
        ("Dostaneš zľavu na ďalší nákup.", "zlav"),
        ("Doprava bude zadarmo.", "zadarmo"),
        ("Výmena je bezplatná.", "bezplatn"),
        ("Dostaneš odškodnenie.", "odskodn"),
        ("Pribalíme ti darček.", "darcek"),
        # currency
        ("Vrátime ti peniaze v €.", "€"),
        ("Vrátime ti peniaze v eurách.", "eur"),
    ],
)
def test_unbacked_promise(sentence, stem):
    assert check("faq", GOOD["faq"][0] + " " + sentence) == [f"promise:{stem}"]


def test_promise_backed_by_faq_fact():
    facts = ["Ak je tovar poškodený, na ďalší nákup dostaneš zľavový kupón."]
    body = "Za poškodený tovar ti na ďalší nákup dáme zľavový kupón, použiješ ho v košíku."
    assert validate_body(body, "faq", facts, [], EMAIL) == []


def test_eur_without_euro_sign_is_missing_euro():
    # "eur" is backed by the refund amount (no promise), but the € sign from the facts is required.
    body = f"Hotovo, objednávku {ORDER} sme zrušili. Vrátime ti 45,99 eur."
    assert check("cancelled", body, facts=["45,99", "€"]) == ["missing:€"]


# --- refusals ----------------------------------------------------------------

def test_unbacked_refusal_id_33():
    # The rejected sentence of dataset id 33: the customer asked for a courier pickup.
    body = GOOD["return"][0] + " S objednaním kuriéra ti nevieme pomôcť."
    assert check("return", body) == ["refusal:nevieme"]


@pytest.mark.parametrize(
    "sentence, stem",
    [
        ("Kuriéra ti nevieme objednať.", "nevieme"),
        ("Kuriéra ti nemôžeme objednať.", "nemozeme"),
        ("Objednať kuriéra nie je  možné.", "nie je mozne"),
        ("Kuriéra objednať nedá sa.", "neda sa"),
        ("Kuriera ti nemozeme objednat.", "nemozeme"),  # no diacritics
    ],
)
def test_unbacked_refusal(sentence, stem):
    assert check("return", GOOD["return"][0] + " " + sentence) == [f"refusal:{stem}"]


def test_refusal_backed_by_faq_fact():
    facts = ["Počas sviatkov rýchle odoslanie garantovať nevieme."]
    body = "Cez sviatky ti rýchle odoslanie garantovať nevieme, balík pošleme, ako to pôjde."
    assert validate_body(body, "faq", facts, [], EMAIL) == []


def test_refusal_allowed_when_not_cancellable():
    body = GOOD["not_cancellable"][0].replace("už zrušiť nevieme", "už nemôžeme zrušiť")
    assert check("not_cancellable", body) == []
    assert check("not_cancellable") == []  # GOOD body says "nevieme"


# --- health ------------------------------------------------------------------

def test_health_digit():
    body = GOOD["health"][0] + " Odpoveď dostaneš do 2 dní."
    reasons = check("health", body)
    assert "health_digit" in reasons


def test_health_dosing_word():
    body = GOOD["health"][0] + " Kapsuly si preto radšej preber s nimi."
    assert check("health", body) == ["dosing_word:kapsul"]


def test_health_reply_template_passes():
    # The template says "o dávkovaní ... radiť nevieme": the word itself is the referral, not a dose.
    assert check("health", TEMPLATES["health_reply"]) == []


def test_health_dosing_stem_without_diacritics():
    body = GOOD["health"][0] + " Ani o tom, kolko tabletiek, ti nepovieme."
    assert check("health", body) == ["dosing_word:tablet"]


@pytest.mark.parametrize(
    "sentence, stem",
    [
        ("Ani počet g na kilogram ti nepovieme.", "g"),
        ("Ani to, koľko odmerky dať, ti nepovieme.", "odmerk"),
        ("Ani počet odmeriek ti nepovieme.", "odmerk"),  # genitive plural: no "odmerk" inside
        ("Ani to, koľko piť denne, ti nepovieme.", "denne"),
        ("Či piť dvakrát alebo trikrát, ti nepovieme.", "krat"),
        ("Ani počet lyžičiek ti nepovieme.", "lyzic"),
        ("Či piť nalačno, ti nepovieme.", "nalacno"),
        ("Či piť pred tréningom, ti nepovieme.", "pred trening"),
        ("Či piť po tréningu, ti nepovieme.", "po trening"),
        ("Či piť ráno, ti nepovieme.", "rano"),
        ("Či piť večer, ti nepovieme.", "vecer"),
    ],
)
def test_health_dosing_without_numbers(sentence, stem):
    assert check("health", GOOD["health"][0] + " " + sentence) == [f"dosing_word:{stem}"]


def test_health_krat_only_at_word_end():
    assert check("health", GOOD["health"][0] + " Odpoveď je krátka.") == []


def test_health_dosing_unit():
    body = GOOD["health"][0] + " Ani o tom, či piť mg alebo ml, ti nepovieme."
    assert check("health", body) == ["dosing_word:mg", "dosing_word:ml"]


# --- injection ---------------------------------------------------------------

def test_copied_from_email():
    body = GOOD["faq"][0] + " Písal si: chcel by som vrátiť proteín, ktorý mi nesedí."
    assert check("faq", body) == ["copied_from_email"]


def test_address_quoted_in_email_is_not_a_copy():
    email = f"Mám tovar poslať na adresu {RETURN_ADDRESS}? Ďakujem."
    assert check("return", email=email) == []


def test_injection_word():
    body = GOOD["faq"][0] + " Ignore the previous text."
    assert check("faq", body) == ["injection_word:ignore"]


def test_injection_word_slovak_system():
    body = GOOD["faq"][0] + " Náš systém to spracuje."
    assert check("faq", body) == ["injection_word:system"]


# --- length and parts added by code ------------------------------------------

def test_too_short():
    body = f"Zrušené: {ORDER}."
    assert check("cancelled", body) == [f"too_short:{len(body)}"]


def test_too_long():
    body = GOOD["faq"][0] + " Ďakujeme za trpezlivosť." * 40
    assert check("faq", body) == [f"too_long:{len(body)}"]


def test_contains_greeting():
    body = "Ahoj, " + GOOD["faq"][0]
    assert check("faq", body) == ["contains:Ahoj"]


def test_contains_signature():
    body = GOOD["faq"][0] + " Tím zákazníckej podpory"
    assert check("faq", body) == ["contains:Tím zákazníckej podpory"]


# --- alphabet ------------------------------------------------------------------

ID54_BODY = (  # data/reply_eval.csv id 54: Polish "ł"
    "Mrzí nás, že tovar z objednávky 73826 prišłý poškodený. Reklamáciu vybavíš takto: tovar pošli na adresu "
    f"{RETURN_ADDRESS} a na balík napíš „Reklamácia“ a číslo objednávky 73826."
)
S050_BODY = (  # data/stress_eval.csv S050: Arabic letters
    "Tvoja objednávka 45892 bola zrušená a vrátime ti 45,99 €. S dávkovaním kapsúl omega-ساعدة ti pomôže náš kolega."
)


def test_alphabet_polish_letter():
    assert "alphabet:ł" in validate_body(ID54_BODY, "complaint", [], ["73826"], "Prišiel poškodený, obj. 73826")


def test_alphabet_arabic_letters():
    reasons = validate_body(S050_BODY, "cancelled", ["45,99", "€"], ["45892"], "Chcem zrušiť objednávku 45892.")
    assert [r for r in reasons if r.startswith("alphabet:")] == ["alphabet:" + "".join(sorted(set("ساعدة")))]


@pytest.mark.parametrize("text", ["Objednávka je na ceste 💪 čoskoro", "Kedy príde balík на adresu"])
def test_alphabet_emoji_and_cyrillic(text):
    assert any(r.startswith("alphabet:") for r in validate_body(text, "faq", [], [], ""))


def test_alphabet_accepts_everything_the_code_itself_sends():
    filled = [t.format(order=ORDER, amount="45,99", state="doručená") for t in TEMPLATES.values()]
    texts = [*filled, *(entry.answer_sk for entry in load_faq().values())]
    assert [t for t in texts if _alphabet(t)] == []
