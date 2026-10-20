"""Pass 1: audio chunks -> transcript, in the original language and script."""
from __future__ import annotations

import re

import numpy as np

from . import model

_FORMAT = (
    "Follow these specific instructions for formatting the answer:\n"
    "* Only output the transcription, with no newlines.\n"
    "* When transcribing numbers, write the digits, i.e. write 1.7 and not one point seven, "
    "and write 3 instead of three."
)
ORIGINAL = "Transcribe the following speech segment in its original language. " + _FORMAT
BY_LANGUAGE = "Transcribe the following speech segment in {lang} into {lang} text. " + _FORMAT


def asr_prompt(lang: str | None) -> str:
    return BY_LANGUAGE.format(lang=lang) if lang and lang.lower() != "auto" else ORIGINAL


def transcribe_chunk(chunk: np.ndarray, lang: str | None = None) -> str:
    # Audio goes before text, as Google's docs recommend.
    messages = [{"role": "user", "content": [
        {"type": "audio", "audio": chunk},
        {"type": "text", "text": asr_prompt(lang)},
    ]}]
    text = model.generate(messages, max_new_tokens=256)
    return re.sub(r"\s+", " ", text.replace("<turn|>", "")).strip()


def transcribe(chunks: list[np.ndarray], lang: str | None = None, progress=None) -> str:
    parts = []
    for i, c in enumerate(chunks):
        if progress:
            progress(f"transcribing chunk {i + 1}/{len(chunks)}")
        parts.append(transcribe_chunk(c, lang))
    return " ".join(p for p in parts if p)
