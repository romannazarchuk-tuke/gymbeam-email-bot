"""Deterministic text helpers: normalization and order-number extraction."""

import re
import unicodedata

_NUMBER_RE = re.compile(r"(?<!\d)(\d{5})(?!\d)")
# A 5-digit number followed by a unit or amount word is a quantity, not an order number
# ("10000 návštevníkov", "50000 EUR", "15000 followerov"). Stems cover the inflections.
_UNIT_AFTER_RE = re.compile(
    r"\s*(?:€|\$|(?:eur|czk|kc|kg|g|ks|ludi|navstevnik\w*|follower\w*|odberatel\w*)\b)"
)
# A currency right before the number is an amount too ("€ 45892", "CZK 45892"). "Kč" normalizes to "kc".
_CURRENCY_BEFORE_RE = re.compile(r"(?:€|\$|\b(?:eur|czk|kc))\s*$")
# A postal code or phone number is not an order number: skip a number with "PSČ", "tel.", "volajte",
# "kontakt" ... at most 2 words before it ("PSČ 81101", "tel. číslo 0905 45892"), or right after
# a short digit group of a phone number ("0905 45892", "+421 905 45892"). Only 1-4 digits, so
# "66481 45892" stays two order numbers (and escalates).
_CONTACT_BEFORE_RE = re.compile(
    r"(?:\b(?:psc|tel|telefon\w*|mobil\w*|volaj\w*|zavolaj\w*|kontakt\w*)\b\W*(?:\w+\W+){0,2}"
    r"|(?<!\d)\d{1,4}[ \t/-]+)$"
)
# For cancellation the number must be marked as an order: obj., objednávka, č., # or "order",
# followed by at most 3 words ("objednávka č. 45892", "obj 63847", "objednávky omylom, 66481 a 66482").
_ORDER_MARKER_RE = re.compile(r"(?:\bobj\w*|\bc\.|#|\border\w*)\W*(?:\w+\W+){0,3}$")

# Sentence ends: . ! ? and line breaks, but not the dot of "obj." / "č." / "čís." (normalized "c.", "cis."),
# otherwise "Nechcem obj. 45892 zrušiť" would separate the negation from the cancel word.
_SENTENCE_END_RE = re.compile(r"(?<!\bobj)(?<!\bc)(?<!\bcis)[.!?]+|\n+")
# "nerušte" is a cancel word too, so a sentence with only that word counts as a negated cancel.
_CANCEL_WORD_RE = re.compile(r"\bzrus\w*|\bstorn\w*|\bnerus\w*|\bnestorn\w*")
_NEGATION_RE = re.compile(
    r"\bnechc\w*|\bnetreb\w*|\bnerus\w*|\bnestorn\w*|\bnemusi\w*|\bnepotreb\w*"
    r"|\bnie je (?:potrebne|nutne|treba)\b"
)


def normalize(text: str) -> str:
    """Lowercase and strip diacritics: 'Súd' -> 'sud', 'ľudí' -> 'ludi'."""
    decomposed = unicodedata.normalize("NFKD", text.lower())
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch))


def _cancel_sentences(normalized: str) -> list[bool]:
    """One entry per sentence with a cancel word: True if that sentence also has a negation."""
    return [
        bool(_NEGATION_RE.search(sentence))
        for sentence in _SENTENCE_END_RE.split(normalized)
        if _CANCEL_WORD_RE.search(sentence)
    ]


def cancel_negated(normalized: str) -> bool:
    """Some sentence with a cancel word also has a negation ("Nechcem, aby ste ju zrušili")."""
    return any(_cancel_sentences(normalized))


def has_cancel_request(normalized: str) -> bool:
    """Some sentence has a cancel word and no negation."""
    return not all(_cancel_sentences(normalized))


def find_order_numbers(text: str) -> list[str]:
    """Standalone 5-digit numbers that are not amounts, de-duplicated, in order of appearance.
    Numbers starting with 0 are skipped: postal codes ("040 01" written as "04001"), not orders."""
    normalized = normalize(text)
    numbers: list[str] = []
    for match in _NUMBER_RE.finditer(normalized):
        if match.group(1).startswith("0"):
            continue
        if _UNIT_AFTER_RE.match(normalized, match.end()):
            continue
        if _CURRENCY_BEFORE_RE.search(normalized, 0, match.start()):
            continue
        if _CONTACT_BEFORE_RE.search(normalized, 0, match.start()):
            continue
        if match.group(1) not in numbers:
            numbers.append(match.group(1))
    return numbers


def is_marked_order_number(text: str, number: str) -> bool:
    """Some occurrence of `number` follows an order marker within a few words."""
    normalized = normalize(text)
    return any(
        _ORDER_MARKER_RE.search(normalized, 0, match.start())
        for match in _NUMBER_RE.finditer(normalized)
        if match.group(1) == number
    )
