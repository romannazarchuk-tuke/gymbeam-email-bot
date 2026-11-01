import pytest

import src.responder as responder
from src.extract import find_order_numbers, is_marked_order_number, normalize


def test_normalize_lowercases_and_strips_diacritics():
    assert normalize("SÚD, Právnik, ľudí, Žalúdok") == "sud, pravnik, ludi, zaludok"


@pytest.mark.parametrize("email_id", [21, 208, 268])  # 10000 návštevníkov, 50000 EUR, 15000 followerov
def test_amounts_are_not_order_numbers(email, email_id):
    assert find_order_numbers(email(email_id)) == []


@pytest.mark.parametrize(
    "email_id, expected",
    [(4, ["66481", "66482"]), (131, ["75421"]), (1, ["68247"])],
)
def test_order_numbers_from_dataset(email, email_id, expected):
    assert find_order_numbers(email(email_id)) == expected


def test_duplicates_are_removed_in_order():
    text = "Tracking pre 75421\nProsím tracking pre 75421, aj 66481"
    assert find_order_numbers(text) == ["75421", "66481"]


@pytest.mark.parametrize(
    "text",
    ["Kúpil som 12345 kg", "Cena 10000 €", "10000€ za partnerstvo", "mám 20000 odberateľov", "12000 ľudí"],
)
def test_units_after_number_are_excluded(text):
    assert find_order_numbers(text) == []


@pytest.mark.parametrize("text", ["123456", "1234", "obj. 1234567"])
def test_only_standalone_five_digit_numbers(text):
    assert find_order_numbers(text) == []


@pytest.mark.parametrize(
    "text",
    ["Hlavná 1, 04001 Košice", "Cena 45892 Kč", "45892 CZK", "€ 45892", "EUR 45892", "$45892",
     "45892$", "kc 45892"],
)
def test_postal_codes_and_currency_amounts_are_not_order_numbers(text):
    assert find_order_numbers(text) == []


@pytest.mark.parametrize(
    "text",
    ["Zrušte objednávku, PSČ 81101.", "Zrušte objednávku, volajte 0905 45892", "+421 905 45892",
     "tel. číslo 0905 45892"],
)
def test_postal_codes_and_phone_numbers_are_not_order_numbers(text):
    assert find_order_numbers(text) == []


def test_order_number_next_to_a_postal_code():
    assert find_order_numbers("Zrušte objednávku 45892, PSČ 81101.") == ["45892"]


def test_two_order_numbers_separated_by_a_space_stay_two():
    # only a 1-4 digit group before counts as a phone prefix, so this still escalates
    assert find_order_numbers("objednávky 66481 45892") == ["66481", "45892"]


@pytest.mark.parametrize(
    "text",
    ["objednávka 45892", "Obj. 45892", "obj 45892", "objednávku č. 45892", "č. 45892", "#45892",
     "order 45892", "objednávky omylom, 66481 a 45892", "Objednávka je jeho, 45892"],
)
def test_marked_order_numbers(text):
    assert is_marked_order_number(text, "45892")


@pytest.mark.parametrize(
    "text",
    ["Zrušte 45892", "45892 objednávka", "Volajte na 45892", "objednávka bola zaplatená včera ráno okolo 45892"],
)
def test_unmarked_numbers(text):
    assert not is_marked_order_number(text, "45892")


def test_unmarked_cancel_escalates(monkeypatch):
    calls = []
    monkeypatch.setattr(responder, "cancel_order", calls.append)
    result = responder.respond("", "Zrušte prosím 45892", use_llm=False)
    assert result.category == "order_cancellation"
    assert result.reason == "order number not marked as an order - needs a human"
    assert calls == []
