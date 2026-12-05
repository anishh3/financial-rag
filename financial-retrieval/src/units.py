"""Attach units to retrieved figures, using only the chunk's own unit metadata."""

from __future__ import annotations

import re
from decimal import Decimal, InvalidOperation

UNIT_NOT_STATED = "unit not stated"

_NUMBER = re.compile(r"^([+\-−]?)(\d[\d,]*(?:\.\d+)?|\.\d+)$")
_BILLION = re.compile(r"^(\d[\d,]*(?:\.\d+)?)\s*billion$", re.IGNORECASE)
_PER_SHARE_TITLE = re.compile(r"\bEPS\b|per (?:equity )?share", re.IGNORECASE)

_CURRENCY = {"USD million": "US$", "INR crore": "₹"}
_SCALE = {"USD million": "million", "INR crore": "crore"}


def _is_per_share(chunk: dict) -> bool:
    # The statements' unit notes read "(in ₹ crore except per share data)", so
    # per-share rows such as EPS are in the currency itself, not crore/million.
    return bool(_PER_SHARE_TITLE.search(str(chunk.get("title") or "")))


def _is_headcount(chunk: dict) -> bool:
    text = f"{chunk.get('title') or ''} {chunk.get('unit_note') or ''}".lower()
    return "employee" in text


def unit_label(chunk: dict, *, in_billions: bool = False) -> str:
    """Human-readable unit for a chunk, e.g. "₹ crore" or "US$ per share"."""
    unit = str(chunk.get("normalized_unit") or "").strip()
    if unit in _CURRENCY:
        if _is_per_share(chunk):
            return f"{_CURRENCY[unit]} per share"
        if in_billions and unit == "USD million":
            return "US$ billion"
        return f"{_CURRENCY[unit]} {_SCALE[unit]}"
    if unit == "percent":
        return "%"
    if unit == "count":
        return "headcount" if _is_headcount(chunk) else "count"
    return UNIT_NOT_STATED


def context_unit(chunk: dict) -> str:
    """Unit line for the model prompt, matching how this chunk's values are written."""
    values = chunk.get("values")
    stated_in_billions = isinstance(values, dict) and any(
        _BILLION.match(str(v).strip()) for v in values.values()
    )
    unit = str(chunk.get("normalized_unit") or "").strip()
    if stated_in_billions and unit in _CURRENCY:
        return f"{_CURRENCY[unit]} (values stated in billions)"
    if unit == "count" and _is_headcount(chunk):
        return "number of employees"
    return unit_label(chunk)


def metric_label(chunk: dict, *, in_billions: bool = False) -> str:
    """Metric name with its unit, so ₹ and US$ rows of one metric stay distinct."""
    title = str(chunk.get("title") or "Evidence")
    return f"{title} ({unit_label(chunk, in_billions=in_billions)})"


def _million_to_billion(number: str) -> str | None:
    try:
        value = Decimal(number.replace(",", "")) / 1000
    except InvalidOperation:
        return None
    text = format(value.normalize(), "f")
    return text


def format_value(value: object, chunk: dict, *, in_billions: bool = False) -> str:
    """Return the cell with its unit attached. Never invents a number."""
    text = str(value or "").strip()
    if not text or "%" in text:
        return text  # Percent cells (growth, margin, share) already carry a unit.

    unit = str(chunk.get("normalized_unit") or "").strip()
    number = _NUMBER.match(text)
    billion = _BILLION.match(text)

    if unit in _CURRENCY:
        symbol = _CURRENCY[unit]
        if billion:
            return f"{symbol} {billion.group(1)} billion"
        if number:
            sign, digits = number.groups()
            if _is_per_share(chunk):
                return f"{sign}{symbol} {digits} per share"
            if in_billions and unit == "USD million":
                converted = _million_to_billion(digits)
                if converted is not None:
                    return f"{sign}{symbol} {converted} billion"
            return f"{sign}{symbol} {digits} {_SCALE[unit]}"
        return text
    if unit == "percent" and number:
        return f"{text}%"
    if unit == "count" and number:
        return f"{text} employees" if _is_headcount(chunk) else f"{text} (count)"
    if number or billion:
        return f"{text} ({UNIT_NOT_STATED})"
    return text  # Words such as "Decline" are not figures.


def billion_metrics(chunks: list[dict]) -> set[str]:
    """Metrics the reports state in billions somewhere (e.g. large deal TCV).

    Million-valued rows of these metrics are shown in billions too, so one
    metric never mixes "3,800" with "3.1 billion".
    """
    titles = set()
    for chunk in chunks:
        values = chunk.get("values")
        if isinstance(values, dict) and any(
            _BILLION.match(str(v).strip()) for v in values.values()
        ):
            titles.add(str(chunk.get("title") or ""))
    return titles
