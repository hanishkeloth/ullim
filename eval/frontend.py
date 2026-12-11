"""Text front end: turn written text into the words the model should speak.

    from frontend import normalise
    normalise("In 1895, winds of 40 mph (64 kph).")   -> "In eighteen ninety-five, winds of forty miles per hour ..."
    normalise("바스코 다 가마(Vasco da Gama)가 17,500마일")  -> "바스코 다 가마가 17500마일"

Why it exists (measured on CV3-Eval, run d1, 2026-11-24):
- English digits were read with Korean number words, because the English training text has
  numbers spelled out and only the Korean text has digits. English numbers are spelled out here.
- Korean digits are read correctly by the model, so they stay; only the thousands comma goes.
- A Latin gloss in brackets after a Korean word made the model stumble and repeat. A person
  reading aloud skips it, and so does this.

No dependencies. The language is chosen per text: any Hangul means Korean rules.
"""
import re

ONES = ("zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen "
        "fifteen sixteen seventeen eighteen nineteen").split()
TENS = "_ _ twenty thirty forty fifty sixty seventy eighty ninety".split()
SCALES = [(10 ** 12, "trillion"), (10 ** 9, "billion"), (10 ** 6, "million"), (1000, "thousand")]
ORDINAL = {"one": "first", "two": "second", "three": "third", "five": "fifth", "eight": "eighth",
           "nine": "ninth", "twelve": "twelfth"}
UNITS = [(r"km/h|kph", "kilometers per hour"), (r"mph", "miles per hour"), (r"km", "kilometers"),
         (r"kg", "kilograms"), (r"cm", "centimeters"), (r"mm", "millimeters"), (r"ft", "feet"),
         (r"lbs?", "pounds")]
CURRENCY = {"$": "dollars", "£": "pounds", "€": "euros"}
HANGUL = re.compile(r"[가-힣]")
NUM = r"\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?"


def cardinal(n: int) -> str:
    if n < 20:
        return ONES[n]
    if n < 100:
        t, o = divmod(n, 10)
        return TENS[t] + ("-" + ONES[o] if o else "")
    if n < 1000:
        h, r = divmod(n, 100)
        return ONES[h] + " hundred" + (" " + cardinal(r) if r else "")
    for size, name in SCALES:
        if n >= size:
            q, r = divmod(n, size)
            return cardinal(q) + " " + name + (" " + cardinal(r) if r else "")
    return str(n)


def ordinal(n: int) -> str:
    words = cardinal(n)
    head, sep, last = words.rpartition("-") if "-" in words.split()[-1] else words.rpartition(" ")
    if last in ORDINAL:
        last = ORDINAL[last]
    elif last.endswith("y"):
        last = last[:-1] + "ieth"
    else:
        last += "th"
    return head + sep + last


def year(n: int) -> str:
    hi, lo = divmod(n, 100)
    if 2000 <= n <= 2009:
        return "two thousand" + (" " + ONES[lo] if lo else "")
    if lo == 0:
        return cardinal(hi) + " hundred"
    return cardinal(hi) + " " + ("oh " + ONES[lo] if lo < 10 else cardinal(lo))


def number(tok: str, as_year: bool = True) -> str:
    """One written number -> English words. A bare four-digit 1100-2099 reads as a year."""
    plain = tok.replace(",", "")
    whole, _, frac = plain.partition(".")
    n = int(whole)
    if as_year and not frac and "," not in tok and len(whole) == 4 and 1100 <= n <= 2099:
        return year(n)
    words = cardinal(n)
    if frac:
        words += " point " + " ".join(ONES[int(d)] for d in frac)
    return words


def english(text: str) -> str:
    t = text
    for sym, name in CURRENCY.items():
        t = re.sub(re.escape(sym) + r"\s*(" + NUM + r")(\s*(?:million|billion|trillion))?",
                   lambda m: number(m.group(1), False) + (m.group(2) or "") + " " + name, t)
    t = re.sub(r"(?<![\w.])\+(?=\d)", "plus ", t)
    t = re.sub(r"(?<=\d)\s*°\s*C\b", " degrees Celsius", t)
    t = re.sub(r"(?<=\d)\s*°\s*F\b", " degrees Fahrenheit", t)
    t = re.sub(r"(?<=\d)\s*°", " degrees", t)
    t = re.sub(r"(?<=\d)\s*%", " percent", t)
    for pat, name in UNITS:
        t = re.sub(r"(?<=\d)\s*(?:" + pat + r")(?![A-Za-z])", " " + name, t)
    t = re.sub(r"\b(\d{4})\s*[-–—]\s*(\d{4})\b",
               lambda m: number(m.group(1)) + " to " + number(m.group(2)), t)
    t = re.sub(r"\b(\d{4})s\b", lambda m: _plural(year(int(m.group(1)))), t)
    t = re.sub(r"\b(\d+)(?:st|nd|rd|th)\b", lambda m: ordinal(int(m.group(1))), t)
    t = re.sub(NUM, lambda m: number(m.group(0)), t)
    t = t.replace("&", " and ")
    return " ".join(t.split())


def _plural(words: str) -> str:
    return words[:-1] + "ies" if words.endswith("y") else words + "s"


def korean(text: str) -> str:
    def bracket(m: re.Match) -> str:
        inner = m.group(1).strip()
        if HANGUL.search(inner):
            return ", " + inner + "\x02"        # real content: keep it, spoken as an aside
        span = re.fullmatch(r"(\d+)\s*[-–—~]\s*(\d+)", inner)
        if span:
            return ", " + span.group(1) + "에서 " + span.group(2) + "\x02"
        return ""                               # Latin gloss, or digits only: not read aloud
    t = re.sub(r"\s*[\(（]([^()（）]*)[\)）]", bracket, text)
    # after a kept aside, a particle joins it ("1539가 창시"); anything else gets a comma.
    # Only at this mark: an ordinary comma in the text is a pause and stays.
    t = re.sub(r"\x02(?=[가-힣]{1,2}(?:\s|[.,?!]|$))", "", t)
    t = re.sub(r"\x02\s*", ", ", t)
    t = re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", t)
    t = re.sub(r"(?<=\d)\s*[–—~]\s*(?=\d)", "에서 ", t)
    t = re.sub(r"(?<=\d)\s*%", "퍼센트", t)
    t = re.sub(r"\s+,", ",", t)
    t = re.sub(r",\s*(?=[,.?!])", "", t)
    t = re.sub(r",\s*$", "", t)
    return " ".join(t.split())


def normalise(text: str, lang: str | None = None) -> str:
    lang = lang or ("ko" if HANGUL.search(text) else "en")
    return korean(text) if lang == "ko" else english(text)


if __name__ == "__main__":
    import sys
    for line in sys.stdin:
        print(normalise(line.rstrip("\n")))
