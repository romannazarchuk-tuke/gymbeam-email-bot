"""Deterministic text helpers: normalization and order-number extraction."""

import re
import unicodedata

_NUMBER_RE = re.compile(r"(?<!\d)(\d{5})(?!\d)")
# A 5-digit number followed by a unit or amount word is a quantity, not an order number
# ("10000 návštevníkov", "50000 EUR", "15000 followerov"). Stems cover the inflections.
_UNIT_AFTER_RE = re.compile(
    r"\s*(?:€|(?:eur|kg|g|ks|ludi|navstevnik\w*|follower\w*|odberatel\w*)\b)"
)


def normalize(text: str) -> str:
    """Lowercase and strip diacritics: 'Súd' -> 'sud', 'ľudí' -> 'ludi'."""
    decomposed = unicodedata.normalize("NFKD", text.lower())
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch))


def find_order_numbers(text: str) -> list[str]:
    """Standalone 5-digit numbers that are not amounts, de-duplicated, in order of appearance."""
    normalized = normalize(text)
    numbers: list[str] = []
    for match in _NUMBER_RE.finditer(normalized):
        if _UNIT_AFTER_RE.match(normalized, match.end()):
            continue
        if match.group(1) not in numbers:
            numbers.append(match.group(1))
    return numbers
