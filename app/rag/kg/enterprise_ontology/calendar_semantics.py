"""Resolve calendar expressions without metric names or model-supplied timestamps."""

import re
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

__all__ = ["CALENDAR_PERIOD", "PERIOD_COMPARISON", "calendar_intervals", "calendar_window", "strip_calendar_window"]

_DIGITS = {char: str(value) for value, char in enumerate("零一二三四五六七八九")}
_DIGITS.update({"〇": "0", "两": "2"})
_NUMBER = r"[0-9零〇一二两三四五六七八九十]{1,4}"
_YEAR = r"(?:[0-9]{4}|[零〇一二两三四五六七八九]{4})"
_CHINESE_MONTH = rf"(?:{_YEAR}\s*年\s*)?{_NUMBER}\s*月(?:\s*{_NUMBER}\s*[日号])?"
_CHINESE_DATE = rf"{_YEAR}\s*年\s*{_NUMBER}\s*月\s*{_NUMBER}\s*[日号]"
_NUMERIC_DATE = r"[0-9]{4}[-/.][0-9]{1,2}(?:[-/.][0-9]{1,2})?"
_CHINESE_RELATIVE = {
    **dict.fromkeys(("本月", "当月", "这个月"), ("month", 0)),
    **dict.fromkeys(("上月", "上个月", "上一个月"), ("month", -1)),
    **dict.fromkeys(("下月", "下个月", "下一个月"), ("month", 1)),
    **dict.fromkeys(("本年", "今年", "当年", "这一年"), ("year", 0)),
    **dict.fromkeys(("去年", "上年", "上一年"), ("year", -1)),
    **dict.fromkeys(("明年", "下年", "下一年"), ("year", 1)),
    **dict.fromkeys(("本周", "这周"), ("week", 0)),
    "上周": ("week", -1),
    "下周": ("week", 1),
    **dict.fromkeys(("今天", "今日"), ("day", 0)),
    **dict.fromkeys(("昨天", "昨日"), ("day", -1)),
    "明天": ("day", 1),
}
_RELATIVE = (
    r"(?:"
    + "|".join(
        word + (r"(?![一二三四五六日天末]|\s*\d)" if _CHINESE_RELATIVE[word][0] == "week" else "")
        for word in sorted(_CHINESE_RELATIVE, key=len, reverse=True)
    )
    + r")"
    r"|\b(?:this|current|last|previous|prior|next)\s+(?:month|year|week)\b"
    r"|\b(?:today|yesterday|tomorrow|current_month)\b"
)
CALENDAR_PERIOD = re.compile(
    rf"(?<![0-9A-Za-z_./-])(?P<numeric>{_NUMERIC_DATE})(?![0-9A-Za-z_+:/.-]|\s+\d{{1,2}}:)"
    rf"|(?<![0-9A-Za-z_])(?P<chinese>{_CHINESE_MONTH})(?![0-9零〇一二两三四五六七八九十])"
    rf"|(?<![0-9A-Za-z_])(?P<year>{_YEAR}\s*年)"
    rf"|(?P<year_context>\b(?:in|during|from)\s+[0-9]{{4}}\b)"
    rf"|(?P<relative>{_RELATIVE})",
    re.IGNORECASE,
)
_CALENDAR_TOKEN = re.compile(
    CALENDAR_PERIOD.pattern + rf"|(?<![0-9A-Za-z_])(?P<day>{_NUMBER}\s*[日号])",
    re.IGNORECASE,
)
_RANGE_JOIN = re.compile(r"\s*(?:至|到|~|～|—|–|\s-\s|\bthrough\b|\bto\b)\s*", re.IGNORECASE)
_UNSUPPORTED = re.compile(
    r"以来|至今(?!\s*年)|之前|之后|以前|以后|早于|晚于|截至|截止|财年|季度|工作日|营业日|交易日|最近|"
    r"(?:近|过去|未来)\s*" + _NUMBER + r"\s*[天日周月年]|"
    r"\b(?:since|before|after|until|fiscal|quarter|recent|past\s+[0-9])\b",
    re.IGNORECASE,
)
_OPEN_START = re.compile(r"从|\bfrom\b", re.IGNORECASE)
_CLOCK_TIME = re.compile(r"[0-9]{1,2}:[0-9]{2}|[0-9]\s*点")
_YEAR_PREFIX = re.compile(r"[0-9零〇一二两三四五六七八九十百千万亿]+\s*年\s*$")
PERIOD_COMPARISON = re.compile(
    r"比较|对比|相比|环比|同比|较上|相较|差异|相差|差(?:了)?多少|"
    r"(?<=[年月日0-9])\s*(?:比|较)\s*(?=[0-9零〇一二两三四五六七八九十本今去上])|"
    r"\b(?:compare|compared|comparing|versus|vs|comparison|(?:month|year)[ -]over[ -](?:month|year))\b",
    re.IGNORECASE,
)
_COMPARISON_OR_HISTORY = re.compile(PERIOD_COMPARISON.pattern + r"|历史|当时|曾经|\bhistorical\b", re.IGNORECASE)
_LITERAL_FILTER_PREFIX = re.compile(r"(?:为|等于|不等于|[=<>≤≥])\s*$")
_OBSERVATION = re.compile(
    rf"(?:\bas\s+(?:of|at)\b|截至|截止(?:到|至)?)\s*[:：]?\s*(?:"
    rf"[0-9]{{4}}-[0-9]{{2}}-[0-9]{{2}}(?:[T ][0-9]{{2}}:[0-9]{{2}}"
    rf"(?::[0-9]{{2}}(?:\.[0-9]{{1,6}})?)?(?:Z|[+-][0-9]{{2}}:[0-9]{{2}})?)?|{_CHINESE_DATE})"
    r"(?![0-9A-Za-z_+:/-])",
    re.IGNORECASE,
)
_BOUNDARY_NOTE = re.compile(
    rf"(?:[，,。；;？?]|^)\s*(?P<lead>包括|包含|含)?\s*(?P<first>{_NUMBER})\s*[日号]\s*(?:和|与|、)\s*"
    rf"(?P<last>{_NUMBER})\s*[日号]\s*(?P<tail>(?:均|都|也)?(?:包括|包含|算在内|算|含))?\s*[。.!！]?\s*$"
)


def _number(text: str) -> int:
    if text.isdecimal():
        return int(text)
    if "十" in text:
        if not re.fullmatch(r"[一二两三四五六七八九]?十[一二三四五六七八九]?", text):
            raise ValueError("Invalid Chinese calendar number")
        tens, ones = text.split("十")
        return int(_DIGITS[tens] if tens else "1") * 10 + int(_DIGITS[ones] if ones else "0")
    return int("".join(char if char.isdecimal() else _DIGITS[char] for char in text))


def _month_window(midnight: datetime, offset: int) -> tuple[datetime, datetime]:
    month = midnight.year * 12 + midnight.month - 1 + offset
    start = midnight.replace(year=month // 12, month=month % 12 + 1, day=1)
    end = start.replace(year=(month + 1) // 12, month=(month + 1) % 12 + 1)
    return start, end


def _relative_period(period: str) -> tuple[str, int]:
    period = period.casefold()
    if period in _CHINESE_RELATIVE:
        unit, offset = _CHINESE_RELATIVE[period]
    elif period in {"today", "yesterday", "tomorrow"}:
        unit, offset = "day", {"today": 0, "yesterday": -1, "tomorrow": 1}[period]
    elif period == "current_month":
        unit, offset = "month", 0
    else:
        relative, unit = period.split()
        offset = {"this": 0, "current": 0, "last": -1, "previous": -1, "prior": -1, "next": 1}[relative]
    return unit, offset


def _relative_window(period: str, reference: datetime) -> tuple[datetime, datetime]:
    unit, offset = _relative_period(period)
    if unit == "month":
        return _month_window(reference, offset)
    if unit == "year":
        year = reference.year + offset
        return reference.replace(year=year, month=1, day=1), reference.replace(year=year + 1, month=1, day=1)
    if unit == "week":
        start = reference + timedelta(days=7 * offset - reference.weekday())
        return start, start + timedelta(days=7)
    start = reference + timedelta(days=offset)
    return start, start + timedelta(days=1)


def _token_window(match: re.Match[str], reference: datetime) -> tuple[datetime, datetime]:
    if match.lastgroup == "relative":
        return _relative_window(match[0], reference)
    parts = [_number(part) for part in re.findall(_NUMBER, match[0])]
    if match.lastgroup in {"year", "year_context"}:
        start = reference.replace(year=parts[0], month=1, day=1)
        return start, start.replace(year=start.year + 1)
    if match.lastgroup == "day":
        start = reference.replace(day=parts[0])
        return start, start + timedelta(days=1)
    explicit_year = match.lastgroup == "numeric" or "年" in match[0]
    year, components = (parts[0], parts[1:]) if explicit_year else (reference.year, parts)
    start = reference.replace(year=year, month=components[0], day=components[1] if len(components) == 2 else 1)
    return (start, start + timedelta(days=1)) if len(components) == 2 else _month_window(start, 0)


def _period_window(
    text: str, matches: list[re.Match[str]], index: int, reference: datetime, anchor: datetime
) -> tuple[tuple[datetime, datetime], int]:
    match = matches[index]
    if match.lastgroup == "chinese" and "年" not in match[0] and _YEAR_PREFIX.search(text[: match.start()]):
        raise ValueError("Calendar year is not recognized")
    window = _token_window(match, reference if match.lastgroup == "relative" else anchor)
    if match.lastgroup == "relative" and index + 1 < len(matches):
        unit, _ = _relative_period(match[0])
        following = matches[index + 1]
        adjacent = not text[match.end() : following.start()].strip()
        subordinate = (unit == "year" and following.lastgroup == "chinese" and "年" not in following[0]) or (
            unit == "month" and following.lastgroup == "day"
        )
        if adjacent and subordinate:
            window = _token_window(following, window[0])
            index += 1
    return window, index


def calendar_intervals(text: str, observed_at: datetime, timezone: str) -> tuple[tuple[datetime, datetime], ...]:
    """Return explicit intervals in text order, with inclusive dates and exclusive local ends.

    Missing years use the observation's local year, or an explicit preceding year.
    A range's omitted end components inherit from its start without guessing year rollover.
    Unsupported or ambiguous expressions return no intervals; invalid calendar dates raise ValueError.
    """
    text = _OBSERVATION.sub("", text)
    if _UNSUPPORTED.search(text) or _CLOCK_TIME.search(text):
        return ()
    reference = observed_at.astimezone(ZoneInfo(timezone)).replace(hour=0, minute=0, second=0, microsecond=0)
    anchor = reference
    matches = list(_CALENDAR_TOKEN.finditer(text))
    windows = []
    has_range = False
    index = 0
    while index < len(matches):
        match = matches[index]
        if match.lastgroup == "day":
            # A repeated inclusive-boundary note is not a second date filter.
            note = _BOUNDARY_NOTE.search(text) if has_range and len(windows) == 1 else None
            if note and (note["lead"] or note["tail"]) and note.start("first") == match.start():
                first, after = windows[0]
                if (first.day, (after - timedelta(days=1)).day) == (_number(note["first"]), _number(note["last"])):
                    break
            return ()
        (start, end), index = _period_window(text, matches, index, reference, anchor)
        if match.lastgroup in {"numeric", "year", "year_context"} or "年" in match[0]:
            anchor = start
        if index + 1 < len(matches) and _RANGE_JOIN.fullmatch(text[matches[index].end() : matches[index + 1].start()]):
            endpoint = matches[index + 1]
            (last, end), index = _period_window(text, matches, index + 1, reference, start)
            if start >= end:
                raise ValueError("Calendar range end precedes its start")
            if endpoint.lastgroup in {"numeric", "year", "year_context"} or "年" in endpoint[0]:
                anchor = last
            has_range = True
        windows.append((start, end))
        index += 1
    if _OPEN_START.search(text) and not has_range:
        return ()
    return tuple(windows)


def calendar_window(text: str, observed_at: datetime, timezone: str) -> tuple[datetime, datetime] | None:
    """Resolve exactly one calendar interval as aware datetimes in the requested timezone."""
    windows = calendar_intervals(text, observed_at, timezone)
    return windows[0] if len(windows) == 1 else None


def strip_calendar_window(text: str, observed_at: datetime, timezone: str) -> str | None:
    """Strip one recognized calendar phrase for exact matching; retain all other qualifiers.

    Comparisons, historical observations, literal filter values and unresolved calendar scopes
    must continue through normal planning rather than a direct metric shortcut.
    """
    if _OBSERVATION.search(text) or _COMPARISON_OR_HISTORY.search(text):
        return None
    if calendar_window(text, observed_at, timezone) is None:
        return None
    matches = list(_CALENDAR_TOKEN.finditer(text))
    # Only remove the actual range, never the requested metric between it and a final note.
    note = _BOUNDARY_NOTE.search(text)
    if note and (note["lead"] or note["tail"]):
        text = text[: note.start()]
        matches = list(_CALENDAR_TOKEN.finditer(text))
    start, end = matches[0].start(), matches[-1].end()
    if _LITERAL_FILTER_PREFIX.search(text[:start]):
        return None
    prefix = re.search(r"(?:从|\bfrom)\s*$", text[:start], re.IGNORECASE)
    if prefix:
        start = prefix.start()
    return text[:start] + text[end:]
