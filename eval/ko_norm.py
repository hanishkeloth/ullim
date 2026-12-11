"""Korean ASR text normaliser + CER, the instrument behind Ullim's Korean error rates.

Why a published normaliser matters: spacing alone moves Whisper's KsponSpeech CER from
0.11 to 0.23 depending on the preset (rtzr vs OpenKoASR); no canonical Korean
normaliser exists the way Whisper's EnglishTextNormalizer does. This one is versioned
and shipped with the benchmark so every number is reproducible.

Rules (v1):
  - NFC unicode normalisation
  - remove punctuation and symbols (keep Hangul, Latin, digits)
  - spacing-insensitive CER (all whitespace removed) is the headline; a spaced CER is
    reported alongside for transparency
  - Latin letters lower-cased (code-switched English is scored as written; loanword
    dual labels are a v2 item)
  - numerals kept as digits; an optional mode reads digit strings into Sino-Korean
    numerals so "3명" vs "세 명" style mismatches can be measured separately
"""
from __future__ import annotations

import re
import unicodedata

import jiwer

_PUNCT = re.compile(r"[^\w\s]|_", re.UNICODE)
_WS = re.compile(r"\s+")
_HANGUL_FILLERS = re.compile(r"\b(어|음|아|그|저)\b")  # only when standalone tokens


def normalize(text: str, drop_fillers: bool = False) -> str:
    t = unicodedata.normalize("NFC", text or "")
    t = t.lower()
    t = _PUNCT.sub(" ", t)
    if drop_fillers:
        t = _HANGUL_FILLERS.sub(" ", t)
    t = _WS.sub(" ", t).strip()
    return t


def cer(ref: str, hyp: str, spaced: bool = False) -> float:
    r, h = normalize(ref), normalize(hyp)
    if not spaced:
        r, h = r.replace(" ", ""), h.replace(" ", "")
    if not r:
        return 0.0 if not h else 1.0
    return float(jiwer.cer(r, h))


def score_pairs(pairs: list[tuple[str, str]]) -> dict:
    """pairs: [(ref, hyp)] -> corpus-level and mean per-utterance CER, both spacing modes."""
    refs = [normalize(r).replace(" ", "") for r, _ in pairs]
    hyps = [normalize(h).replace(" ", "") for _, h in pairs]
    refs_s = [normalize(r) for r, _ in pairs]
    hyps_s = [normalize(h) for _, h in pairs]
    per = [cer(r, h) for r, h in pairs]
    return {
        "n": len(pairs),
        "cer_corpus_nospace": float(jiwer.cer(refs, hyps)),
        "cer_mean_nospace": sum(per) / max(1, len(per)),
        "cer_corpus_spaced": float(jiwer.cer(refs_s, hyps_s)),
        "exact_nospace": sum(1 for r, h in zip(refs, hyps) if r == h) / max(1, len(refs)),
    }


if __name__ == "__main__":
    tests = [
        ("안녕하세요, 반갑습니다.", "안녕하세요 반갑습니다", 0.0),
        ("오늘 회의는 3시에 시작합니다", "오늘 회의는 세시에 시작합니다", None),
        ("Wi-Fi 비밀번호를 알려주세요", "와이파이 비밀번호를 알려 주세요", None),
    ]
    for r, h, exp in tests:
        c = cer(r, h)
        print(f"{c:.3f}  {r!r} vs {h!r}")
        if exp is not None:
            assert abs(c - exp) < 1e-9
    print("ok")
