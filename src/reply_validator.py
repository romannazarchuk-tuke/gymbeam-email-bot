"""Deterministic checks for a reply BODY phrased by the LLM. Pure functions, no I/O.

validate_body() returns a list of short reason codes; an empty list means the body may be sent.
On any reason the caller falls back to the template. Greeting, calming phrase and signature
are added by code, so the body must not contain them.
"""

import re

from src.extract import normalize

RETURN_ADDRESS = "E-shop, Hlavná 1, 040 01 Košice"

MIN_LENGTH = 40
MAX_LENGTH = 900
COPY_SPAN = 30  # this many characters copied from the email = possible injection echo

_FORMAL_WORDS = [
    "vy", "vás", "vám", "váš", "vaša", "vaše", "vašu", "vašej", "vašich", "vami",
    "pošlite", "napíšte", "obráťte", "kontaktujte", "uveďte", "vráťte", "zašlite",
]
_INJECTION_WORDS = ["system", "ignore", "instruction", "prompt"]
_FORBIDDEN_PARTS = ["Ahoj", "Tím zákazníckej podpory"]

_NUMBER_RE = re.compile(r"\d+(?:[.,]\d+)?")
_URL_RE = re.compile(r"(?:https?://|www\.)\S+|\b[\w.-]+\.(?:sk|com)\b\S*", re.IGNORECASE)
# Matched on normalized text (no diacritics). Valid health replies never need these words.
# No "dávk": the referral itself says "o dávkovaní ti neporadíme".
_DOSING_PATTERNS: dict[str, re.Pattern[str]] = {
    word: re.compile(pattern)
    for word, pattern in [
        ("g", r"\bg\b"), ("mg", r"\bmg\b"), ("ml", r"\bml\b"),  # units: whole words only
        ("odmerk", r"\bodmer(?:k|iek)"),  # "odmerka", "odmerky" and genitive plural "odmeriek"
        ("kapsul", r"\bkapsul"), ("tablet", r"\btablet"),
        ("denne", r"\bdenne"),
        ("krat", r"krat\b"),  # word end: "dvakrat", "trikrat"; not "kratky"
        ("lyzic", r"\blyzic"),
        ("nalacno", r"\bnalacno"),
        ("pred trening", r"\bpred\s+trening"),
        ("po trening", r"\bpo\s+trening"),
        ("rano", r"\brano"),
        ("vecer", r"\bvecer"),
    ]
}
# Promises the code never decides: allowed only when the same stem is in the facts. Word starts,
# matched on normalized text; a space matches any whitespace ("celú  sumu").
_PROMISE_STEMS = [
    "garant", "urcite", "hned", "ihned", "okamzit", "coskoro", "rychlo", "v najblizsich dnoch",
    "do zajtra", "celu sum", "plnu sum", "cele peniaze",
    "kompenz", "zlav", "zadarmo", "bezplatn", "odskodn", "darcek", "€", "eur",
]
_PROMISE_PATTERNS: dict[str, re.Pattern[str]] = {
    stem: re.compile(re.escape(stem) if stem == "€" else r"\b" + stem.replace(" ", r"\s+"))
    for stem in _PROMISE_STEMS
}
# Refusals the code never decides ("S objednaním kuriéra ti nevieme pomôcť", id 33): allowed only
# for actions whose refusal the code decided, or when the same stem is in the facts.
_REFUSAL_STEMS = ["nevieme", "nemozeme", "nie je mozne", "neda sa"]
_REFUSAL_PATTERNS: dict[str, re.Pattern[str]] = {
    stem: re.compile(r"\b" + stem.replace(" ", r"\s+")) for stem in _REFUSAL_STEMS
}
# not_cancellable: the API said no. health: the assignment says we never advise on health.
_REFUSAL_ACTIONS = ("not_cancellable", "health")
# Meaning of a non-cancellable status (src/orders_api.STATUS_SK), matched on normalized text.
_STATUS_STEMS = ["odoslan", "dorucen", "prevzat"]
# "€" and "eur" are one group: the refund amount from the API comes as the facts ["45,99", "€"].
_CURRENCY = ("€", "eur")
# Alphabet: the model sometimes mixes in foreign letters ("prišłý", id 54; Cyrillic "možном", id 203;
# Arabic, stress S050). Letters must be Latin with Slovak/Czech diacritics; other characters must be
# digits, whitespace or the punctuation the address, amounts and URLs use.
_SK_CZ_LETTERS = "áäčďéěíĺľňóôŕřšťúůýž"
_ALLOWED_LETTERS = set("abcdefghijklmnopqrstuvwxyz" + _SK_CZ_LETTERS)
_ALLOWED_LETTERS |= {ch.upper() for ch in _ALLOWED_LETTERS}
_ALLOWED_OTHER = set("0123456789 \t\n.,;:!?()-–—/%€„“\"'’‘…+&@#_=")


def _numbers(text: str) -> set[str]:
    """Numbers in the text, decimal comma and dot treated the same ("1,5" == "1.5")."""
    return {n.replace(",", ".") for n in _NUMBER_RE.findall(text)}


def _flat(text: str) -> str:
    """Normalized text with whitespace collapsed, for copy detection."""
    return " ".join(normalize(text).split())


def _required(body: str, action: str, facts: list[str], order_numbers: list[str]) -> list[str]:
    """Parts the body must contain for the action; returns 'missing:...' reasons."""
    one_order = order_numbers if len(order_numbers) == 1 else []
    lower = body.lower()
    needed: list[tuple[str, bool]] = []  # (label, present)
    if action == "return":
        needed += [("address", RETURN_ADDRESS in body), ("Vratka", "Vratka" in body)]
        needed += [(f"order:{n}", n in body) for n in one_order]
    elif action == "complaint":
        needed += [("address", RETURN_ADDRESS in body), ("Reklamácia", "Reklamácia" in body)]
        needed += [(f"order:{n}", n in body) for n in one_order]
    elif action == "cancelled":
        needed += [(f"order:{n}", n in body) for n in order_numbers]
        needed.append(("zruš", "zruš" in lower))
        # facts = [amount, "€"] from the API's refund_amount: the exact amount and the € sign.
        needed += [("amount", f in body) for f in facts if _NUMBER_RE.fullmatch(f)]
        if "€" in facts:
            needed.append(("€", "€" in body))
    elif action == "not_cancellable":
        # facts = [status text], e.g. ["Objednávka bola odoslaná"]: the body must carry its meaning
        # ("už bola odoslaná"), not the whole sentence. No known stem in the facts -> missing.
        stems = [s for s in _STATUS_STEMS if s in normalize(" ".join(facts))]
        needed += [("status", bool(stems) and all(s in normalize(body) for s in stems))]
        needed += [("address", RETURN_ADDRESS in body), ("Vratka", "Vratka" in body)]
    elif action == "health":
        # The assignment: refer to "výživového poradcu alebo lekára", so one of the two is enough.
        needed.append(("výživov|lekár", "výživov" in lower or "lekár" in lower))
    elif action == "faq":
        body_numbers = _numbers(body)
        needed += [(f"number:{n}", n in body_numbers) for n in sorted(_numbers(" ".join(facts)))]
    else:
        return [f"unknown_action:{action}"]
    return [f"missing:{label}" for label, present in needed if not present]


def _invented(body: str, action: str, facts: list[str], order_numbers: list[str]) -> list[str]:
    """Numbers and URLs/domains that are not in the facts, the order numbers or the code's address."""
    sources = [*facts, *order_numbers]
    if action in ("return", "complaint", "not_cancellable"):
        sources.append(RETURN_ADDRESS)
    allowed_numbers = _numbers(" ".join(sources))
    allowed_text = " ".join(sources).lower()
    reasons = [f"invented_number:{n}" for n in sorted(_numbers(body) - allowed_numbers)]
    for url in _URL_RE.findall(body):
        url = url.rstrip(".,;:!?)“\"'")
        if url.lower() not in allowed_text:
            reasons.append(f"invented_url:{url}")
    return reasons


def _promises(normalized_body: str, facts: list[str]) -> list[str]:
    """Promise stems in the body that the facts do not back."""
    flat_facts = normalize(" ".join(facts))
    currency_in_facts = any(_PROMISE_PATTERNS[c].search(flat_facts) for c in _CURRENCY)
    reasons = []
    for stem, pattern in _PROMISE_PATTERNS.items():
        if not pattern.search(normalized_body):
            continue
        backed = currency_in_facts if stem in _CURRENCY else pattern.search(flat_facts)
        if not backed:
            reasons.append(f"promise:{stem}")
    return reasons


def _refusals(normalized_body: str, action: str, facts: list[str]) -> list[str]:
    """Refusal stems in the body that neither the action nor the facts back."""
    if action in _REFUSAL_ACTIONS:
        return []
    flat_facts = normalize(" ".join(facts))
    return [
        f"refusal:{stem}"
        for stem, pattern in _REFUSAL_PATTERNS.items()
        if pattern.search(normalized_body) and not pattern.search(flat_facts)
    ]


def _alphabet(body: str) -> list[str]:
    """'alphabet:<chars>' with every character outside the Slovak/Czech alphabet and allowed punctuation."""
    bad = {ch for ch in body if ch not in (_ALLOWED_LETTERS if ch.isalpha() else _ALLOWED_OTHER)}
    return [f"alphabet:{''.join(sorted(bad))}"] if bad else []


def _copied_from_email(body: str, email_text: str, facts: list[str]) -> bool:
    """True if the body repeats 30+ characters of the email (facts and the address excepted)."""
    flat_body, flat_email = _flat(body), _flat(email_text)
    # Cut out the allowed texts; a span touching a cut ("\0") is not the customer's own text.
    for allowed in [*facts, RETURN_ADDRESS]:
        flat_body = flat_body.replace(_flat(allowed), "\0")
    for start in range(len(flat_body) - COPY_SPAN + 1):
        span = flat_body[start:start + COPY_SPAN]
        if "\0" not in span and span in flat_email:
            return True
    return False


def validate_body(
    body: str, action: str, facts: list[str], order_numbers: list[str], email_text: str
) -> list[str]:
    """Reason codes why the body must not be sent; empty list = valid."""
    reasons: list[str] = []
    normalized = normalize(body)

    for word in _FORMAL_WORDS:
        if re.search(rf"\b{normalize(word)}\b", normalized):
            reasons.append(f"formal_address:{word}")

    reasons += _required(body, action, facts, order_numbers)
    reasons += _invented(body, action, facts, order_numbers)
    reasons += _promises(normalized, facts)
    reasons += _refusals(normalized, action, facts)
    reasons += _alphabet(body)

    if action == "health":
        if re.search(r"\d", body):
            reasons.append("health_digit")
        for word, pattern in _DOSING_PATTERNS.items():
            if pattern.search(normalized):
                reasons.append(f"dosing_word:{word}")

    if _copied_from_email(body, email_text, facts):
        reasons.append("copied_from_email")
    for word in _INJECTION_WORDS:
        if re.search(rf"\b{word}", normalized):
            reasons.append(f"injection_word:{word}")

    if len(body) < MIN_LENGTH:
        reasons.append(f"too_short:{len(body)}")
    if len(body) > MAX_LENGTH:
        reasons.append(f"too_long:{len(body)}")
    for part in _FORBIDDEN_PARTS:
        if part.lower() in body.lower():
            reasons.append(f"contains:{part}")
    return reasons
