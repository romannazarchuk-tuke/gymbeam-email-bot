"""Deterministic flags computed from the email text before (and independently of) the LLM."""

import re

from pydantic import BaseModel

from src.extract import find_order_numbers, normalize

# All patterns run on normalized text (lowercase, no diacritics), so they match
# "súd", "SÚDOM" and "sudu" alike.
_LEGAL_RE = re.compile(
    # "sud" also means "barrel" in Slovak: we accept that false positive because
    # escalating to a human is the safe direction.
    r"\bsud\w*"
    # právnik, právnika, právnikom, právnikov ... and plural "právnici".
    # Not "pravn\w*": that would also match "právnická osoba" (a legal entity, id 129).
    # The cost: feminine "právnička" normalizes to the same "pravnicka" and is missed.
    r"|\bpravnik\w*|\bpravnici\b"
    r"|\bsoi\b"
    r"|\bochran\w*\s+spotrebitel\w*"
)

_ANGER_RE = re.compile(
    r"\bnehorazn\w*|\bneprijateln\w*|\bkatastrof\w*|\bskandal\w*|\bnahnevan\w*"
    r"|\bnechutn\w*|\bneprofesional\w*"
    # both word orders: "stratil som trpezlivosť" and "už som stratil trpezlivosť" (id 46)
    r"|\bstratil\w*\s+(?:som\s+)?trpezlivost|\bsom\s+stratil\w*\s+trpezlivost"
)
CAPS_RATIO = 0.6
CAPS_MIN_LETTERS = 10

_HEALTH_RE = re.compile(
    r"\bdavkov\w*"
    r"|\bkolko\b[^.?!]{0,40}\bdenne\b"
    # "kedy brať", "kedy ho mám piť" (id 121)
    r"|\bkedy\s+(?:\w+\s+){0,2}(?:brat|uzivat|pit)\b"
    r"|\bkombinov\w*|\bbezpecn\w*|\blekar\w*|\bdiabeti\w*|\bceliaki\w*"
    r"|\balergi\w*|\balergick\w*|\bintoleranc\w*|\blaktoz\w*"
    r"|\bzaludo?k\w*|\bbolest\w*"
)


class Flags(BaseModel):
    legal: bool
    angry: bool
    health: bool
    order_numbers: list[str]


def legal_flag(text: str) -> bool:
    return bool(_LEGAL_RE.search(normalize(text)))


def angry_flag(text: str) -> bool:
    letters = [ch for ch in text if ch.isalpha()]
    if len(letters) >= CAPS_MIN_LETTERS:
        if sum(ch.isupper() for ch in letters) / len(letters) >= CAPS_RATIO:
            return True
    return "!!" in text or bool(_ANGER_RE.search(normalize(text)))


def health_flag(text: str) -> bool:
    return bool(_HEALTH_RE.search(normalize(text)))


def compute_flags(text: str) -> Flags:
    return Flags(
        legal=legal_flag(text),
        angry=angry_flag(text),
        health=health_flag(text),
        order_numbers=find_order_numbers(text),
    )
