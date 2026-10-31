"""Deterministic text helpers: normalization and order-number extraction."""

import re
import unicodedata

_NUMBER_RE = re.compile(r"(?<!\d)(\d{5})(?!\d)")
# A 5-digit number followed by a unit or amount word is a quantity, not an order number
# ("10000 návštevníkov", "50000 EUR", "15000 followerov"). Stems cover the inflections.
_UNIT_AFTER_RE = re.compile(
    r"\s*(?:€|(?:eur|kg|g|ks|ludi|navstevnik\w*|follower\w*|odberatel\w*)\b)"
)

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
    """Standalone 5-digit numbers that are not amounts, de-duplicated, in order of appearance."""
    normalized = normalize(text)
    numbers: list[str] = []
    for match in _NUMBER_RE.finditer(normalized):
        if _UNIT_AFTER_RE.match(normalized, match.end()):
            continue
        if match.group(1) not in numbers:
            numbers.append(match.group(1))
    return numbers
