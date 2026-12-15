"""Match scalar inputs in an ontology plan against the user's own words."""

import re
from decimal import Decimal
from functools import cached_property

from app.rag.kg.enterprise_ontology.definition import PropertyDefinition, Scalar

_CALENDAR_DATE = re.compile(r"(\d{4})\s*年\s*(\d{1,2})\s*月(?:\s*(\d{1,2})\s*日)?")
_TIMESTAMP = re.compile(r"(\d{4}-\d{2}-\d{2})[T ](\d{2}:\d{2}(?::\d{2}(?:\.\d{1,6})?)?(?:Z|[+-]\d{2}:\d{2})?)")
_NUMBER = re.compile(
    r"(?<![a-zA-Z0-9_./:+-])(?P<percent>百分之\s*)?"
    r"(?P<value>[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)"
    r"(?![a-zA-Z0-9_:/+-]|\.\d|\s*[年月日时分秒])(?P<suffix>\s*[%％])?"
)
_CN_DIGITS = {c: str(i) for i, c in enumerate("零一二三四五六七八九")}
_CN_DIGITS.update({"两": "2", "〇": "0"})
_CN_QUANTITY = re.compile(
    r"(?<![零〇一二两三四五六七八九十百千万亿])(?:百分之[零〇一二两三四五六七八九十]+|"
    r"[零〇一二两三四五六七八九十]+(?=\s*(?:[个件台笔单张元份]|块钱?\s*的)))"
)


def _quantity(match: re.Match[str]) -> str:
    raw = match[0].removeprefix("百分之")
    if raw in _CN_DIGITS:
        number = _CN_DIGITS[raw]
    elif re.fullmatch(r"[一二两三四五六七八九]?十[一二三四五六七八九]?", raw):
        tens, ones = raw.split("十")
        number = _CN_DIGITS.get(tens, "1") + _CN_DIGITS.get(ones, "0")
    else:
        return match[0]
    return "百分之" + number if match[0].startswith("百分之") else number


def _date(match: re.Match[str]) -> str:
    month = f"{match[1]}-{int(match[2]):02}"
    return f"{month}-{int(match[3]):02}" if match[3] else month


class QuestionValues:
    def __init__(self, text: str):
        self.text = text

    @cached_property
    def normalized(self) -> str:
        return _CALENDAR_DATE.sub(_date, self.text)

    @cached_property
    def quantities(self) -> str:
        return _CN_QUANTITY.sub(_quantity, self.normalized)

    @cached_property
    def numbers(self) -> set[tuple[Decimal, bool]]:
        return {
            (Decimal(item["value"].replace(",", "")), bool(item["percent"] or item["suffix"]))
            for item in _NUMBER.finditer(self.quantities)
        }

    def supports(self, name: str, value: Scalar, field: PropertyDefinition) -> bool:
        if isinstance(value, bool) and field.type != "boolean":
            return False
        try:
            parsed = field.parse(value)
        except ValueError:
            return False
        if isinstance(parsed, bool):
            literal = "true|yes" if parsed else "false|no"
            chinese = "是|真" if parsed else "否|假"
            return bool(
                re.search(
                    rf"(?<![A-Za-z0-9_])(?:{literal})(?![A-Za-z0-9_])|(?:^|[=:：\s])(?:{chinese})(?=$|[，。！？,.\s])",
                    self.text,
                    re.IGNORECASE,
                )
            )
        if isinstance(parsed, (int, float)):
            return (Decimal(str(parsed)), name.endswith("percent")) in self.numbers
        if not isinstance(value, str) or not value.strip():
            return False
        if timestamp := _TIMESTAMP.fullmatch(value):
            pattern = rf"(?<![0-9A-Za-z_-]){timestamp[1]}[T ]{re.escape(timestamp[2])}(?![0-9A-Za-z_+:-]|\.\d)"
            return re.search(pattern, self.normalized) is not None
        pattern = re.compile(r"(?<![A-Za-z0-9_-])" + re.escape(value) + r"(?![A-Za-z0-9_-])")
        return bool(pattern.search(self.text) or pattern.search(self.normalized))
