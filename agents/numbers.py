"""The number check: every number an agent writes must come from what it was given.

Phase 5 found factual errors in agent summaries (numbers that were not in the data). This
check is deterministic: it lists every number in an agent's text and flags each one that
matches no number of the facts, catalog and earlier decisions the agent received. A flag
does not block anything: it is shown to the person next to the text, and recorded.

A number in the text matches a given number when they are equal once the given one is
rounded half up, or cut, to the text's decimals (0.979592 matches 0.98, 0.97 and 0.9796, not
0.96), also as a percentage (0.326 matches 32.6% and 33%; 32.6% matches 0.326). A whole
number without a percent sign must be given exactly (0.98 does not make "1" a fact). Thousands separators are read ("30,000" is 30000).
Digits inside names (PAY_AMT1, X2, 2nd) are not numbers.

    flags = check({"analysis": text}, facts, catalog_text, earlier)   # [{"number", "where"}]
"""
import math
import re
from decimal import ROUND_DOWN, ROUND_HALF_UP, Decimal, InvalidOperation

# A number standing alone: not part of a name (letters, digits, underscore around it), with
# optional thousands separators, decimals, and a percent sign.
NUMBER = re.compile(r"(?<![\w.])-?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?%?(?![\w])")
MESSAGE = "not found in the facts, please verify"   # shown with every flag (Block L review)


def numbers_in(text: str) -> list[str]:
    return [m.group(0) for m in NUMBER.finditer(text or "")]


def _value(token: str) -> tuple[Decimal, int, bool] | None:
    """(value, decimals, is_percent) of a token as written."""
    percent = token.endswith("%")
    body = token.rstrip("%").replace(",", "")
    try:
        value = Decimal(body)
    except InvalidOperation:
        return None
    decimals = len(body.split(".")[1]) if "." in body else 0
    return value, decimals, percent


def _walk(value, out: list) -> None:
    if isinstance(value, bool) or value is None:
        return
    if isinstance(value, (int, float)):
        if math.isfinite(value):
            out.append(Decimal(repr(value)) if isinstance(value, float) else Decimal(value))
    elif isinstance(value, str):
        out.extend(v for v, _, _ in filter(None, map(_value, numbers_in(value))))
    elif isinstance(value, dict):
        for k, v in value.items():
            _walk(k, out)
            _walk(v, out)
    elif isinstance(value, (list, tuple)):
        for v in value:
            _walk(v, out)


def allowed_numbers(*given) -> list[Decimal]:
    """Every number in what the agent received (texts, JSON-like values), and each one as a
    percentage too (0.326 -> 32.6)."""
    values: list[Decimal] = []
    for item in given:
        _walk(item, values)
    return values + [v * 100 for v in values] + [v / 100 for v in values]


def _matches(token: str, allowed: list[Decimal]) -> bool:
    parsed = _value(token)
    if parsed is None:
        return True
    value, decimals, percent = parsed
    if not decimals and not percent:
        return value in allowed
    quantum = Decimal(1).scaleb(-decimals)
    for v in allowed:
        try:
            if value in (v.quantize(quantum, rounding=ROUND_HALF_UP), v.quantize(quantum, rounding=ROUND_DOWN)):
                return True
        except InvalidOperation:  # too many digits to round: compare as is
            if v == value:
                return True
    return False


def unsupported(text: str, allowed: list[Decimal]) -> list[str]:
    """The numbers of `text` that match nothing given, in order, without repeats."""
    flags = []
    for token in numbers_in(text):
        if not _matches(token, allowed) and token not in flags:
            flags.append(token)
    return flags


def check(texts: dict[str, str], *given) -> list[dict]:
    """[{"number", "where", "message"}] for each unsupported number of each text (where: its label)."""
    allowed = allowed_numbers(*given)
    return [{"number": n, "where": where, "message": MESSAGE}
            for where, text in texts.items() for n in unsupported(text, allowed)]

