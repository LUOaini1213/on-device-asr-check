"""One way of writing a sentence, applied to every reference and every model output.

The models write differently: one gives "1978年", another "一九七八年"; one adds full stops,
another never does. Without this step the score would count writing style as mishearing.
The rules were fixed before any test recording was scored (docs/design.md, section 5).
"""
import re
import unicodedata
from functools import lru_cache

HAN = r"\u3400-\u4dbf\u4e00-\u9fff"
DIGITS = "零一二三四五六七八九"
# Two characters for one spoken number: "两" and "二" for 2, "〇" for 0, "幺" for 1.
FOLD = str.maketrans({"〇": "零", "两": "二", "幺": "一"})
# Traditional forms that OpenCC leaves alone: 緊接著 is 紧接着, but 著名 stays.
LEFT_OVER = str.maketrans({"牠": "它", "妳": "你", "吋": "寸"})
ZHE = re.compile("(?<![名显原巨编专论土遗合])著(?![名作称者书述])")


@lru_cache(maxsize=1)
def _converter():
    from opencc import OpenCC

    return OpenCC("t2s")


def spell_digits(digits: str) -> str:
    """Read digit by digit, as people read a year or a telephone number."""
    return "".join(DIGITS[int(d)] for d in digits)


def spell_number(number: int) -> str:
    """Read as a quantity: 1050 -> 一千零五十."""
    if number == 0:
        return DIGITS[0]
    text = ""
    for unit, name in ((10**8, "亿"), (10**4, "万")):
        part, number = divmod(number, unit)
        if part:
            text += spell_number(part) + name
        if text and 0 < number < unit // 10:
            text += "" if text.endswith("零") else "零"
    gap = False
    for unit, name in ((1000, "千"), (100, "百"), (10, "十"), (1, "")):
        part, number = divmod(number, unit)
        if part:
            if gap and not text.endswith("零"):
                text += "零"
            text += DIGITS[part] + name
            gap = False
        elif text:
            gap = True
    return text[1:] if text.startswith("一十") else text


def _quantity(match: re.Match) -> str:
    whole, _, decimals = match.group().partition(".")
    if len(whole) > 12:
        return spell_digits(whole)
    return spell_number(int(whole)) + ("点" + spell_digits(decimals) if decimals else "")


def _numbers(text: str) -> str:
    text = re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", text)
    # A year is read digit by digit. "1000-1300年" and "(2006)" are years too.
    year = r"[12]\d{3}"
    text = re.sub(rf"(?<!\d)({year})\s*[-–—~至到]\s*({year})(?=\s*年)",
                  lambda m: spell_digits(m[1]) + "到" + spell_digits(m[2]), text)
    text = re.sub(rf"(?<!\d){year}(?=\s*年)", lambda m: spell_digits(m[0]), text)
    text = re.sub(rf"(?<=\()\s*{year}\s*(?=\))", lambda m: spell_digits(m[0].strip()), text)
    # Clock times: 06:30 -> 六点三十, 7:05 -> 七点零五, 8:00 -> 八点.
    text = re.sub(r"(?<!\d)(\d{1,2}):([0-5]\d)(?!\d)", _clock, text)
    text = re.sub(r"(\d+(?:\.\d+)?)\s*%", r"百分之\1", text)
    text = re.sub(r"(?<=\d)\s*:\s*(?=\d)", "比", text)
    text = re.sub(r"(?<=\d)\s*[-–—~]\s*(?=\d)", "到", text)
    return re.sub(r"\d+(?:\.\d+)?", _quantity, text)


def _clock(match: re.Match) -> str:
    hour, minute = int(match[1]), match[2]
    if minute == "00":
        return spell_number(hour) + "点"
    return spell_number(hour) + "点" + ("零" if minute[0] == "0" else "") + spell_number(int(minute))


def _fraction(match: re.Match) -> str:
    whole, top, bottom = match.groups()
    return (whole + "又" if whole else "") + spell_number(int(bottom)) + "分之" + spell_number(int(top))


def spoken(text: str) -> str:
    """The sentence in simplified characters with digits written as they are said. Punctuation is still there."""
    # "29¾" must become 二十九又四分之三, so the whole part is kept away from the fraction.
    text = re.sub(r"(?<=\d)(?=[¼-¾⅐-⅞])", " ", text)
    text = unicodedata.normalize("NFKC", text).lower()
    text = "".join(c for c in unicodedata.normalize("NFD", text) if not unicodedata.combining(c))
    text = ZHE.sub("着", _converter().convert(text).translate(LEFT_OVER)).replace("'", "").replace("’", "")
    text = re.sub(r"(?:(\d+) )?(\d+)\u2044(\d+)", _fraction, text)
    text = re.sub(r"(?<=[\u4e00-\u9fffa-z])\s*/\s*(?=小时|分钟|秒|天|年|人)", "每", text)  # 公里/小时 is said 公里每小时
    return _numbers(text)


def normalise(text: str) -> list[str]:
    """Return the units that are compared: one per Chinese character, one per Latin word."""
    text = spoken(text).translate(FOLD)
    # "u s a" and "u.s.a." are one spoken abbreviation, the same as "usa".
    text = re.sub(r"(?<![a-z])[a-z](?:[\s.]+[a-z](?![a-z]))+", lambda m: re.sub(r"[\s.]", "", m[0]), text)
    return re.findall(rf"[{HAN}]|[a-z]+", text)


def han_only(units: list[str]) -> list[str]:
    return [u for u in units if not u.isascii()]
