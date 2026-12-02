"""Speak unambiguous written quantities in a Mandarin target manuscript."""

import re


DIGITS = "零一二三四五六七八九"
INPUT_SYMBOLS = "%％¥￥/"
# The boundaries keep a version, IP address or ASCII identifier in one piece.
LEFT = r"(?<![A-Za-z0-9_./:+-])"
RIGHT = r"(?![A-Za-z0-9_:/+-]|\.[A-Za-z0-9])"
AMOUNT = r"[+-]?(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)(?:\.[0-9]+)?"
UNSIGNED_AMOUNT = r"(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)(?:\.[0-9]+)?"
DATE = re.compile(LEFT + r"(?:(?P<year>[0-9]{4})年)?(?P<month>[0-9]{1,2})月(?P<day>[0-9]{1,2})(?P<suffix>[日号])")
ISO_DATE = re.compile(LEFT + r"(?P<year>[0-9]{4})(?P<sep>[-/])(?P<month>[0-9]{1,2})(?P=sep)(?P<day>[0-9]{1,2})" + RIGHT)
YEAR = re.compile(LEFT + r"([0-9]{4})年")
CLOCK = re.compile(LEFT + r"([0-9]{1,2})[:：]([0-9]{2})(?:[:：]([0-9]{2}))?" + RIGHT)
FRACTION = re.compile(LEFT + r"(?P<num>[0-9]{1,6})/(?P<den>[0-9]{1,6})" + RIGHT)
RANGE_QUANTITY = re.compile(
    LEFT + r"(?P<currency>[¥￥])?(?P<low>" + AMOUNT + r")(?P<low_unit>[%％]|元)?"
    + r"\s*[-–—~～]\s*"
    + r"(?P<high_currency>[¥￥])?(?P<high>" + UNSIGNED_AMOUNT + r")(?P<unit>[%％]|元)?" + RIGHT
)
QUANTITY = re.compile(LEFT + r"(?P<currency>[¥￥])?(?P<value>" + AMOUNT + r")(?P<unit>[%％]|元)?" + RIGHT)


def digit_names(value):
    return "".join(DIGITS[int(digit)] for digit in value)


def integer_name(value):
    if len(value) > 12 or len(value) > 1 and value.startswith("0"):
        return digit_names(value)
    words = []
    skipped = False
    groups = value.zfill(12)
    for start, group_unit in ((0, "亿"), (4, "万"), (8, "")):
        group = groups[start:start + 4]
        if group == "0000":
            skipped = bool(words)
            continue
        if words and (skipped or group[0] == "0"):
            words.append("零")
        skipped = False
        pending_zero = False
        significant = group.lstrip("0")
        places = ("千", "百", "十", "")[-len(significant):]
        for char, place in zip(significant, places):
            if char == "0":
                pending_zero = True
                continue
            if pending_zero:
                words.append("零")
            if words or char != "1" or place != "十":
                words.append(DIGITS[int(char)])
            words.append(place)
            pending_zero = False
        words.append(group_unit)
    return "".join(words) or "零"


def date_reading(match):
    year = match["year"]
    month, day = int(match["month"]), int(match["day"])
    if year == "0000" or not 1 <= month <= 12 or not 1 <= day <= 31:
        return match[0]
    suffix = match.groupdict().get("suffix", "日")
    return (digit_names(year) + "年" if year else "") + integer_name(str(month)) + "月" + integer_name(str(day)) + suffix


def clock_reading(match):
    hour, minute, second = match.groups()
    if int(hour) > 23 or int(minute) > 59 or second and int(second) > 59:
        return match[0]
    context = match.string[:match.start()].rstrip()
    if re.search(r"(?:比分|比例|比值)[是为]?$", context):
        return "比".join(integer_name(str(int(n))) for n in match.groups() if n is not None)
    if minute == "00" and second is None:
        return integer_name(str(int(hour))) + "点整"
    minutes = "零" if minute == "00" else integer_name(minute)
    seconds = ("零" if second == "00" else integer_name(second)) + "秒" if second else ""
    return integer_name(str(int(hour))) + "点" + minutes + "分" + seconds


def fraction_reading(match):
    numerator, denominator = int(match["num"]), int(match["den"])
    if denominator == 0:
        return match[0]
    return integer_name(str(denominator)) + "分之" + integer_name(str(numerator))


def _number_phrase(value):
    sign = {"-": "负", "+": "正"}.get(value[0], "")
    whole, point, fraction = value.lstrip("+-").replace(",", "").partition(".")
    return sign + integer_name(whole) + ("点" + digit_names(fraction) if point else "")


def range_quantity_reading(match):
    currency = match["currency"] or match["high_currency"]
    low_unit, unit = match["low_unit"], match["unit"]
    if not (currency or low_unit or unit):
        return match[0]
    if currency and (low_unit in ("%", "％") or unit in ("%", "％")):
        raise ValueError("请分别写出金额和百分比。")
    is_percent = low_unit in ("%", "％") or unit in ("%", "％")
    left = ("百分之" if is_percent else "") + _number_phrase(match["low"])
    right = ("百分之" if is_percent else "") + _number_phrase(match["high"])
    suffix = "元" if (currency or unit == "元" or low_unit == "元") else ""
    if low_unit == "元" and suffix:
        left += "元"
    return left + "到" + right + suffix


def quantity_reading(match):
    value, unit, currency = match["value"], match["unit"], match["currency"]
    # Preserve bare integers and labels such as 版本2.1 or 编号03.14.
    if not (unit or currency or "." in value):
        return match[0]
    if not (unit or currency) and match.string[:match.start()].rstrip().endswith(("版本", "编号", "型号")):
        return match[0]
    if currency and unit in ("%", "％"):
        raise ValueError("请分别写出金额和百分比。")
    number = _number_phrase(value)
    if unit in ("%", "％"):
        return ("负" if number.startswith("负") else "正" if number.startswith("正") else "") + "百分之" + number.lstrip("+-负正")
    return number + ("元" if currency or unit == "元" else "")


def reading_units(text, *, replacements=None):
    """Return the reading and the ranges of quantities that must stay together."""
    text = text.replace("〇", "零")
    rules = ((DATE, date_reading), (ISO_DATE, date_reading),
             (YEAR, lambda match: digit_names(match[1]) + "年"),
             (CLOCK, clock_reading), (FRACTION, fraction_reading),
             (RANGE_QUANTITY, range_quantity_reading), (QUANTITY, quantity_reading))
    matches = [(match.start(), priority, match)
               for priority, (pattern, _) in enumerate(rules) for match in pattern.finditer(text)]
    parts, spans = [], []
    original_end = spoken_end = 0
    for start, priority, match in sorted(matches, key=lambda item: item[:2]):
        if start < original_end:
            continue
        reading = rules[priority][1](match)
        if reading == match[0]:
            continue
        literal = text[original_end:start]
        parts.extend((literal, reading))
        begin = spoken_end + len(literal)
        spoken_end = begin + len(reading)
        spans.append((begin, spoken_end))
        if replacements is not None:
            replacements.append((spoken_end, match.end() - spoken_end))
        original_end = match.end()
    parts.append(text[original_end:])
    spoken = "".join(parts)
    if any(symbol in spoken for symbol in INPUT_SYMBOLS):
        raise ValueError("请将这处金额、百分比或斜杠写成希望朗读的中文。")
    return spoken, spans
