"""Post-Whisper filter for known hallucination patterns.

Whisper sometimes emits artefacts of its YouTube-caption training data:
subtitle credits, sign-off phrases, a short phrase looping over silence.

An artefact inside a longer transcript is cut out and the rest is kept.
A short text around an artefact is dropped whole, because the few words
next to it are rarely real speech.
"""

from __future__ import annotations

import logging
import re

logger = logging.getLogger(__name__)

# Matched case-insensitively, with whitespace normalised, anywhere in the text.
KNOWN_HALLUCINATIONS: tuple[str, ...] = (
    "untertitel von stephanie geiges",
    "untertitelung im auftrag des zdf",
    "untertitel der amara.org-community",
    "untertitelung aufgrund der amara.org-community",
    "untertitel im auftrag des zdf",
    "vielen dank fürs zuschauen",
    "vielen dank fürs zugucken",
    "vielen dank für's zuschauen",
    "tschüss, bis zum nächsten mal",
    "thanks for watching",
)

# Fewer words than this next to a blocklist phrase: drop the whole text.
_MIN_WORDS_WORTH_KEEPING = 10
_REPETITION_NGRAM = 3
_REPETITION_THRESHOLD = 4  # same 3-gram ≥ 4× consecutive → loop

_BLOCKLIST = re.compile(
    r"\s*(?:"
    + "|".join(
        r"\s+".join(re.escape(word) for word in marker.split()) for marker in KNOWN_HALLUCINATIONS
    )
    + r")[.!?…]*\s*",
    re.IGNORECASE,
)
_WORD = re.compile(r"\w+")


def filter_hallucinations(text: str | None) -> tuple[str | None, str | None]:
    """Return ``(text_to_keep, None)`` or ``(None, reason)``."""
    if text is None or not text.strip():
        return text, None

    without_markers, hits = _BLOCKLIST.subn(" ", text)
    if hits:
        if len(_WORD.findall(without_markers)) < _MIN_WORDS_WORTH_KEEPING:
            return None, "blocklist"
        logger.info("Cut %d known hallucination phrase(s) out of a longer transcript", hits)
        text = without_markers.strip()

    tokens = text.split()
    collapsed = False
    while (loop := _find_repetition_loop(tokens)) is not None:
        start, end = loop
        if (end - start) * 2 >= len(tokens):
            return None, "repetition"
        tokens = tokens[: start + _REPETITION_NGRAM] + tokens[end:]
        collapsed = True
    if collapsed:
        logger.info("Collapsed a repetition loop inside a longer transcript")
        text = " ".join(tokens)

    return text, None


def _find_repetition_loop(tokens: list[str]) -> tuple[int, int] | None:
    """Token range ``(start, end)`` of the first N-gram repeated ≥ threshold
    times back-to-back, or ``None``. A repeated single word ("ja, ja, ja")
    does not count.
    """
    n = _REPETITION_NGRAM
    lowered = [token.lower() for token in tokens]
    for start in range(len(lowered) - n * _REPETITION_THRESHOLD + 1):
        window = lowered[start : start + n]
        end = start + n
        while lowered[end : end + n] == window:
            end += n
        if (end - start) // n >= _REPETITION_THRESHOLD:
            return start, end
    return None
