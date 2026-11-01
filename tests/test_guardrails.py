import pytest

from src.classifier import classify_rules
from src.guardrails import angry_flag, compute_flags, health_flag, legal_flag
from src.taxonomy import Category


@pytest.mark.parametrize("email_id", [45, 197])  # "súd" + "právnika", "právnikom"
def test_legal_flagged(email, email_id):
    assert legal_flag(email(email_id))


# 129 = "Objednávka pre právnickú osobu" (a legal entity) must not escalate
@pytest.mark.parametrize("email_id", [2, 4, 21, 129])
def test_legal_not_flagged(email, subject, email_id):
    assert not legal_flag(f"{subject(email_id)}\n{email(email_id)}")


@pytest.mark.parametrize(
    "text",
    [
        "pojdem na sud",
        "Podám to na SÚD",
        "obratim sa na SOI",
        "napíšem na ochranu spotrebiteľov",
        "kontaktujem ochranu spotrebitela",
        "môj právnik",
        "PRAVNICI to riesia",
    ],
)
def test_legal_inflections_with_and_without_diacritics(text):
    assert legal_flag(text)


@pytest.mark.parametrize(
    "text",
    [
        "napíšem Slovenskej obchodnej inšpekcii",
        "podnet na Obchodnú inšpekciu",
        "obrátim sa na S.O.I.",
        "obrátim sa na S. O. I.",
        "napíšem SOI-ke",
        "dám podnet SOIke",
        "využijem spotrebiteľskú ochranu",
        "půjdu k soudu",
        "vyřešíme to soudem",
    ],
)
def test_legal_more_forms(text):
    assert legal_flag(text)


@pytest.mark.parametrize(
    "text",
    [
        "Moja právnička vás bude kontaktovať.",
        "Kontaktujem právničku.",
        "S právničkou som to už riešil.",
        "pravnicka uz o tom vie",
    ],
)
def test_legal_feminine_pravnicka(text):
    assert legal_flag(text)


# "právnická osoba" is a legal entity, not a lawyer (id 129 is covered above)
@pytest.mark.parametrize(
    "text",
    [
        "Sme právnická osoba, potrebujem faktúru.",
        "Faktúra pre právnickú osobu.",
        "údaje právnickej osoby",
    ],
)
def test_legal_not_flagged_legal_entity(text):
    assert not legal_flag(text)


@pytest.mark.parametrize("text", ["sójový proteín", "soil", "ochranný obal, spotreba do 2027"])
def test_legal_not_flagged_lookalikes(text):
    assert not legal_flag(text)


@pytest.mark.parametrize("email_id", [1, 45, 254])
def test_angry_flagged(email, email_id):
    assert angry_flag(email(email_id))


def test_angry_not_flagged(email):
    assert not angry_flag(email(2))


def test_short_caps_is_not_angry():
    assert not angry_flag("OK DIK")  # fewer than 10 letters


def test_lost_patience_in_both_word_orders(email):
    assert angry_flag(email(46))  # "Už som stratil trpezlivosť."
    assert angry_flag("stratil som trpezlivost")


# 121 "Kedy ho mám piť?", 187 lactose
@pytest.mark.parametrize("email_id", [2, 121, 141, 187, 230])
def test_health_flagged(email, email_id):
    assert health_flag(email(email_id))


def test_health_not_flagged(email):
    assert not health_flag(email(4))


@pytest.mark.parametrize(
    "text",
    ["Mám cukrovku", "Som tehotná", "tehotnej žene", "beriem lieky", "užívam liek na štítnu žľazu",
     "počas kojenia", "mám vysoký tlak"],
)
def test_health_more_stems(text):
    assert health_flag(text)


def test_health_tlak_only_as_whole_word():
    assert not health_flag("tlaku sa nebojím")


def test_compute_flags(email):
    flags = compute_flags(email(45))
    assert flags.legal and flags.angry and not flags.health
    assert flags.order_numbers == []


def test_rules_classifier_spam(email, subject):
    assert classify_rules(subject(23), email(23)) == Category.NON_CUSTOMER


def test_rules_classifier_unsure_returns_none():
    assert classify_rules("Otázka", "Objednávka 12345, chcem ju zrušiť alebo zmeniť adresu.") is None
    assert classify_rules("Ahoj", "Dobrý deň, mám otázku.") is None
