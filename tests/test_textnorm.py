import pytest

from asrcheck.textnorm import han_only, normalise, spell_number


@pytest.mark.parametrize("number, words", [
    (0, "零"), (7, "七"), (10, "十"), (15, "十五"), (20, "二十"), (100, "一百"), (105, "一百零五"),
    (110, "一百一十"), (1000, "一千"), (1050, "一千零五十"), (4892, "四千八百九十二"),
    (10500, "一万零五百"), (19500, "一万九千五百"), (100050, "十万零五十"), (400000, "四十万"),
    (2000000, "二百万"), (120000000, "一亿二千万"), (100000001, "一亿零一")])
def test_quantities_are_read_aloud(number, words):
    assert spell_number(number) == words


@pytest.mark.parametrize("written, spoken", [
    ("1978 年签署", "一九七八年签署"),                       # a year, digit by digit
    ("公元 1000-1300 年", "公元一零零零到一三零零年"),       # both ends of a range of years
    ("《天使》(2006)将", "天使二零零六将"),                  # a year alone in brackets
    ("1,400 名", "一千四百名"),                              # a quantity with a comma
    ("增长了 8%。", "增长了百分之八"),
    ("30%", "百分之三十"),
    ("6.5 级", "六点五级"),
    ("06:30 至 07:30", "六点三十至七点三十"),                # clock times
    ("7:05", "七点零五"), ("8:00", "八点"),
    ("比分是 3:2", "比分是三比二"),
    ("10-60分钟", "十到六十分钟"),
    ("70 公里/小时", "七十公里每小时"),
    ("29¾ 英寸", "二十九又四分之三英寸"),
    ("２０ 世纪 70 年代", "二十世纪七十年代"),               # full-width digits
])
def test_numbers_match_the_way_they_are_said(written, spoken):
    assert "".join(normalise(written)) == "".join(normalise(spoken))


def test_two_ways_to_write_the_same_spoken_number_are_one():
    assert normalise("两百") == normalise("二百") == normalise("200")
    assert normalise("二〇〇八年") == normalise("2008年")


def test_traditional_characters_punctuation_and_spaces_do_not_count():
    assert normalise("這些 理論，表明！") == normalise("这些理论表明")
    assert normalise("緊接著，牠跑了") == normalise("紧接着它跑了")
    assert "".join(normalise("著名的名著")) == "著名的名著"
    assert normalise("三英吋") == normalise("三英寸") and normalise("妳好") == normalise("你好")


def test_a_latin_word_is_one_unit_and_case_or_accents_do_not_count():
    assert normalise("Pa amb Oli 是") == ["pa", "amb", "oli", "是"]
    assert normalise("bien élevé") == ["bien", "eleve"]
    assert normalise("U S A") == normalise("U.S.A.") == normalise("usa") == ["usa"]
    assert normalise("Daru l-Badya") == ["daru", "l", "badya"]


def test_a_real_mistake_still_counts():
    assert normalise("需求和欲望") != normalise("需求合欲望")
    assert normalise("十五") != normalise("五十")
    assert normalise("他说") != normalise("她说")


def test_han_only_drops_latin_words():
    assert han_only(normalise("穿 T 恤")) == ["穿", "恤"]


def test_empty_text_gives_nothing():
    assert normalise("") == normalise("……。") == []
