"""Korean pronunciation key: write a normalised Korean string the way it is said.

    from ko_pron import key
    key("부딪칠") == key("부딪힐")      # both 부디칠
    key("8월")   == key("팔월")

Why it exists (measured 2026-11-24 on CV3-Eval Korean): more than half of the character errors
that the recognizer-based score charges to every system are spelling variants of the same
sounds (매어/메어, 못 본 체/못 본 채, 팔월/8월, 같이/가치). No voice can fix those. Comparing
pronunciation keys instead of spellings counts only what a listener could hear.

The key applies the standard pronunciation rules that do not need a dictionary: number reading,
h-aspiration, liaison, palatalisation, final-consonant neutralisation, nasal and liquid
assimilation, tensing after a stop, and the vowel mergers of present-day Seoul speech
(ㅐ/ㅔ, ㅒ/ㅖ, ㅙ/ㅚ/ㅞ). It is deliberately conservative: lax/tense initial consonants (스/쓰),
weak ㅎ between voiced sounds (심히/심이) and the particle 의/에 stay different.
Spaces are ignored, as in the spelling-based score.

No dependencies. `python ko_pron.py` runs the self-test.
"""
import re

ON = list("ㄱㄲㄴㄷㄸㄹㅁㅂㅃㅅㅆㅇㅈㅉㅊㅋㅌㅍㅎ")
VO = list("ㅏㅐㅑㅒㅓㅔㅕㅖㅗㅘㅙㅚㅛㅜㅝㅞㅟㅠㅡㅢㅣ")
CO = [""] + list("ㄱㄲㄳㄴㄵㄶㄷㄹㄺㄻㄼㄽㄾㄿㅀㅁㅂㅄㅅㅆㅇㅈㅊㅋㅌㅍㅎ")
SPLIT = {"ㄳ": "ㄱㅅ", "ㄵ": "ㄴㅈ", "ㄶ": "ㄴㅎ", "ㄺ": "ㄹㄱ", "ㄻ": "ㄹㅁ", "ㄼ": "ㄹㅂ", "ㄽ": "ㄹㅅ",
         "ㄾ": "ㄹㅌ", "ㄿ": "ㄹㅍ", "ㅀ": "ㄹㅎ", "ㅄ": "ㅂㅅ"}
NEUTRAL = {"ㄱ": "ㄱ", "ㄲ": "ㄱ", "ㅋ": "ㄱ", "ㄳ": "ㄱ", "ㄺ": "ㄱ", "ㄴ": "ㄴ", "ㄵ": "ㄴ", "ㄶ": "ㄴ",
           "ㄷ": "ㄷ", "ㅅ": "ㄷ", "ㅆ": "ㄷ", "ㅈ": "ㄷ", "ㅊ": "ㄷ", "ㅌ": "ㄷ", "ㅎ": "ㄷ", "ㄹ": "ㄹ",
           "ㄼ": "ㄹ", "ㄽ": "ㄹ", "ㄾ": "ㄹ", "ㅀ": "ㄹ", "ㅁ": "ㅁ", "ㄻ": "ㅁ", "ㅂ": "ㅂ", "ㅍ": "ㅂ",
           "ㅄ": "ㅂ", "ㄿ": "ㅂ", "ㅇ": "ㅇ", "": ""}
ASPIRATE = {"ㄱ": "ㅋ", "ㄷ": "ㅌ", "ㅂ": "ㅍ", "ㅈ": "ㅊ"}
TENSE = {"ㄱ": "ㄲ", "ㄷ": "ㄸ", "ㅂ": "ㅃ", "ㅅ": "ㅆ", "ㅈ": "ㅉ"}
NASAL = {"ㄱ": "ㅇ", "ㄷ": "ㄴ", "ㅂ": "ㅁ"}
# a stop before a tense or aspirated consonant is not heard as a separate sound; ㄷ takes the place of what follows
SAME_PLACE = {"ㄱ": "ㄲㅋ", "ㄷ": "ㄸㅌㅆㅉㅊㄲㅋㅃㅍ", "ㅂ": "ㅃㅍ"}
VOWEL_MERGE = {"ㅐ": "ㅔ", "ㅒ": "ㅖ", "ㅙ": "ㅞ", "ㅚ": "ㅞ"}

SINO = ["", "일", "이", "삼", "사", "오", "육", "칠", "팔", "구"]
NATIVE_ADN = ["", "한", "두", "세", "네", "다섯", "여섯", "일곱", "여덟", "아홉"]
NATIVE_TENS = ["", "열", "스무", "서른", "마흔", "쉰", "예순", "일흔", "여든", "아흔"]
NATIVE_TENS_FULL = ["", "열", "스물", "서른", "마흔", "쉰", "예순", "일흔", "여든", "아흔"]
NATIVE_COUNTERS = ("시간", "마리", "사람", "가지", "명", "개", "살", "잔", "권", "병", "장", "달", "곳", "시")


def sino(n: int) -> str:
    if n == 0:
        return "영"
    out = ""
    for size, name in ((10 ** 12, "조"), (10 ** 8, "억"), (10 ** 4, "만")):
        if n >= size:
            q, n = divmod(n, size)
            out += ("" if q == 1 and name == "만" else sino(q)) + name
    for size, name in ((1000, "천"), (100, "백"), (10, "십")):
        if n >= size:
            q, n = divmod(n, size)
            out += ("" if q == 1 else SINO[q]) + name
    return out + SINO[n]


def native(n: int) -> str:
    t, o = divmod(n, 10)
    return (NATIVE_TENS[t] if o == 0 else NATIVE_TENS_FULL[t]) + NATIVE_ADN[o]


def read_numbers(text: str) -> str:
    def one(m: re.Match) -> str:
        digits, rest = m.group(1), text[m.end():]
        n = int(digits)
        if digits.startswith("0") and len(digits) > 1:      # codes and phone numbers: digit by digit
            return "".join("공" if d == "0" else SINO[int(d)] for d in digits)
        if rest.startswith("월") and n in (6, 10):
            return "유" if n == 6 else "시"
        if 0 < n < 100 and rest.startswith(NATIVE_COUNTERS) and not rest.startswith("시대"):
            return native(n)
        return sino(n)
    return re.sub(r"(\d+)", one, text.replace(",", ""))


def split(ch: str) -> list[str] | None:
    code = ord(ch) - 0xAC00
    if not 0 <= code < 11172:
        return None
    return [ON[code // 588], VO[code % 588 // 28], CO[code % 28]]


def join(s: list[str]) -> str:
    return chr(0xAC00 + ON.index(s[0]) * 588 + VO.index(s[1]) * 28 + CO.index(s[2]))


def key(text: str) -> str:
    """Pronunciation key of a normalised Korean string (punctuation already removed)."""
    text = read_numbers(text).replace(" ", "")
    syl = [split(ch) or ch for ch in text]
    pairs = [(a, b) for a, b in zip(syl, syl[1:]) if isinstance(a, list) and isinstance(b, list)]

    for cur, nxt in pairs:                                   # pass 1: ㅎ, liaison, palatalisation
        c, o = cur[2], nxt[0]
        if c and o == "ㅎ" and c not in ("ㄴ", "ㄹ", "ㅁ", "ㅇ", "ㅎ", "ㄶ", "ㅀ", "ㄻ"):
            first, last = (SPLIT[c][0], SPLIT[c][1]) if c in SPLIT else ("", c)
            nxt[0] = "ㅊ" if last == "ㅈ" else ASPIRATE[NEUTRAL[last]]
            cur[2] = first
            continue
        if c in ("ㅎ", "ㄶ", "ㅀ"):
            rest = {"ㅎ": "", "ㄶ": "ㄴ", "ㅀ": "ㄹ"}[c]
            if o in ASPIRATE:
                cur[2], nxt[0] = rest, ASPIRATE[o]
                continue
            if o == "ㅅ":
                cur[2], nxt[0] = rest, "ㅆ"
                continue
            if o == "ㄴ":
                cur[2] = rest or "ㄴ"
                continue
            if o == "ㅇ":
                c = cur[2] = rest
        if c and c != "ㅇ" and o == "ㅇ":
            if c in SPLIT:
                cur[2], moved = SPLIT[c][0], SPLIT[c][1]
                moved = "ㅆ" if moved == "ㅅ" else moved
            else:
                cur[2], moved = "", c
            if nxt[1] == "ㅣ" and moved in ("ㄷ", "ㅌ"):
                moved = "ㅈ" if moved == "ㄷ" else "ㅊ"
            nxt[0] = moved

    for s in syl:                                            # pass 2: final consonants
        if isinstance(s, list):
            s[2] = NEUTRAL[s[2]]

    for cur, nxt in pairs:                                   # pass 3: assimilation and tensing
        c, o = cur[2], nxt[0]
        if c in NASAL and o in ("ㄴ", "ㅁ"):
            cur[2] = NASAL[c]
        elif c in ("ㅁ", "ㅇ") and o == "ㄹ":
            nxt[0] = "ㄴ"
        elif c in ("ㄱ", "ㅂ") and o == "ㄹ":
            cur[2], nxt[0] = NASAL[c], "ㄴ"
        elif c == "ㄴ" and o == "ㄹ":
            cur[2] = "ㄹ"
        elif c == "ㄹ" and o == "ㄴ":
            nxt[0] = "ㄹ"
        elif c in ("ㄱ", "ㄷ", "ㅂ") and o in TENSE:
            nxt[0] = TENSE[o]
        c, o = cur[2], nxt[0]
        if c in SAME_PLACE and o in SAME_PLACE[c]:           # 죽게 -> 주께, 헛개비 -> 허깨비
            cur[2] = ""

    out = []
    for s in syl:
        if isinstance(s, list):
            s[1] = VOWEL_MERGE.get(s[1], s[1])
            if s[1] == "ㅢ" and s[0] != "ㅇ":
                s[1] = "ㅣ"
            if s[1] == "ㅖ" and s[0] not in ("ㅇ", "ㄹ"):
                s[1] = "ㅔ"
            out.append(join(s))
        else:
            out.append(s)
    return "".join(out)


def edit_distance(a: str, b: str) -> int:
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


SAME = [("부딪칠것처럼", "부딪힐것처럼"), ("팔에매어달렸다", "팔에메어달렸다"), ("더운팔월도", "더운8월도"),
        ("못본체하는", "못본채하는"), ("일년내내", "1년내내"), ("허깨비의", "헛개비의"), ("일을죽게", "일을주께"),
        ("기업가치개발", "기업같이개발"), ("간난이", "갓난이"), ("땀에배어", "땀에베어"), ("원재어머니", "원제어머니"),
        ("3시에", "세시에"), ("20명", "스무명"), ("6월", "유월"), ("많다", "만타"), ("않아", "아나"),
        ("국물", "궁물"), ("신라", "실라"), ("좋은", "조은"), ("못하다", "모타다"), ("값이", "갑씨")]
DIFFERENT = [("스러졌다", "쓰러졌다"), ("선비는", "한비는"), ("평생을", "북경생을"), ("음성에", "운성에"),
             ("다만", "아만"), ("심히", "심이"), ("보건에", "복원에")]

if __name__ == "__main__":
    bad = 0
    for a, b in SAME:
        ok = key(a) == key(b)
        bad += not ok
        print("same     ", "ok  " if ok else "FAIL", a, b, "->", key(a), key(b))
    for a, b in DIFFERENT:
        ok = key(a) != key(b)
        bad += not ok
        print("different", "ok  " if ok else "FAIL", a, b, "->", key(a), key(b))
    print("self-test:", "passed" if not bad else f"{bad} failed")
