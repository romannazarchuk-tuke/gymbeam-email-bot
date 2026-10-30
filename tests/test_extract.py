import pytest

from src.extract import find_order_numbers, normalize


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
