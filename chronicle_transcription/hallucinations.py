"""Post-Whisper filter for known hallucination patterns.

Whisper is trained on a corpus heavy in YouTube auto-captions and
periodically emits artefacts from that training data — German
``"Untertitel von Stephanie Geiges"``, looping ``"Vielen Dank fürs
Zuschauen"``, repeating short phrases on silence/music. The pipeline
used to store all of this in ``messages.transcription`` and the manual-
correction flow had to clean each one up by hand.

This module is the first line of defence. ``filter_hallucinations(text)``
either returns the original text unchanged, or returns ``None`` plus a
short tag describing why it was rejected. The sidecar route calls it
between the backend's inference and the HTTP response; a ``None`` here
becomes ``"text": null`` on the wire, which the pipeline cache treats
as "do not cache" so the next pipeline run can re-attempt if the user
later wants to.
"""

from __future__ import annotations

import re

# Well-known German YouTube-auto-caption artefacts that Whisper occasionally
# produces on unintelligible / silent / music audio. Match is case-
# insensitive, whitespace-normalised, substring-based. A small English
# entry handles the analogous "Thanks for watching" pattern.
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

_WHITESPACE = re.compile(r"\s+")
_REPETITION_NGRAM = 3
_REPETITION_THRESHOLD = 4  # same 3-gram ≥ 4× consecutive → loop


def filter_hallucinations(text: str | None) -> tuple[str | None, str | None]:
    """Inspect Whisper output; return ``(clean_text, reason)``.

    ``reason`` is ``None`` when the text passes through unchanged. A
    non-empty reason means ``clean_text`` is ``None`` and the caller
    should treat the transcription as missing.
    """
    if text is None or not text.strip():
        return text, None

    normalised = _WHITESPACE.sub(" ", text).strip().lower()

    for marker in KNOWN_HALLUCINATIONS:
        if marker in normalised:
            return None, "blocklist"

    if _has_repetition_loop(normalised):
        return None, "repetition"

    return text, None


def _has_repetition_loop(normalised: str) -> bool:
    """Return True when the same N-gram repeats ≥ threshold times back-to-back.

    Catches the classic Whisper looping failure mode (``"das ist gut. das
    ist gut. das ist gut. …"``) without flagging ordinary repetition
    like ``"ja, ja, ja"`` (a 1-gram, not a 3-gram).
    """
    tokens = normalised.split()
    if len(tokens) < _REPETITION_NGRAM * _REPETITION_THRESHOLD:
        return False

    for start in range(len(tokens) - _REPETITION_NGRAM * _REPETITION_THRESHOLD + 1):
        window = tuple(tokens[start : start + _REPETITION_NGRAM])
        hits = 1
        cursor = start + _REPETITION_NGRAM
        while cursor + _REPETITION_NGRAM <= len(tokens):
            if tuple(tokens[cursor : cursor + _REPETITION_NGRAM]) == window:
                hits += 1
                cursor += _REPETITION_NGRAM
                if hits >= _REPETITION_THRESHOLD:
                    return True
            else:
                break
    return False
