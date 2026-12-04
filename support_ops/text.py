"""Small text helpers shared by retrieval and order-number extraction."""
from __future__ import annotations

import re

_AR_DIACRITICS = re.compile(r"[ً-ْـ]")
_AR_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩", "0123456789")
_AR_LETTER = re.compile(r"[؀-ۿ]")


def normalize(text: str) -> str:
    """Lower-case, strip Arabic diacritics, unify Arabic letter variants, map Arabic digits."""
    text = text.translate(_AR_DIGITS).lower()
    text = _AR_DIACRITICS.sub("", text)
    text = re.sub("[أإآ]", "ا", text)
    return text.replace("ى", "ي").replace("ة", "ه")


def has_arabic(text: str) -> bool:
    return bool(_AR_LETTER.search(text))
