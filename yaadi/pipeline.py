from __future__ import annotations

import time
from pathlib import Path

from . import audio, dates, extract, model, transcribe
from .schema import Result


def run(path: str | Path, ref: str | None = None, asr_lang: str | None = None, progress=None) -> Result:
    say = progress or (lambda _m: None)
    ref_dt = dates.parse_ref(ref)
    tl = time.perf_counter()
    if model.loaded() is False:
        say("loading model (first run only)")
    model.load()
    load_s = time.perf_counter() - tl
    t0 = time.perf_counter()
    say("decoding audio")
    wav = audio.load_audio(path)
    chunks = audio.chunk_audio(wav)
    t1 = time.perf_counter()
    transcript = transcribe.transcribe(chunks, asr_lang, say)
    t2 = time.perf_counter()
    say("extracting tasks")
    ext = extract.extract(transcript, ref_dt)
    t3 = time.perf_counter()
    return Result(
        language_detected=ext.language_detected, transcript=transcript, tasks=ext.tasks,
        reference_time=ref_dt.isoformat(),
        timings={"audio_s": round(len(wav) / audio.SAMPLE_RATE, 1), "chunks": len(chunks), "model_load": round(load_s, 1),
                 "decode": round(t1 - t0, 2), "pass1_transcribe": round(t2 - t1, 2),
                 "pass2_extract": round(t3 - t2, 2), "total": round(t3 - t0, 2),
                 "peak_vram_gb": round(model.peak_vram_gb(), 2)},
    )


def run_oneshot(path: str | Path, ref: str | None = None) -> Result:
    """Audio -> JSON in a single model call (<=28 s notes). Used only to justify the two-pass design."""
    from . import extract as ex

    ref_dt = dates.parse_ref(ref)
    t0 = time.perf_counter()
    wav = audio.chunk_audio(audio.load_audio(path))[0]
    system = ex.SYSTEM.format(ref=ref_dt.isoformat(), weekday=ref_dt.strftime("%A"),
                              calendar=dates.calendar_table(ref_dt))
    messages = [{"role": "system", "content": system},
                {"role": "user", "content": [{"type": "audio", "audio": wav},
                                             {"type": "text", "text": "Transcript is in the audio above. Return the JSON object."}]}]
    raw = model.generate(messages, max_new_tokens=400)
    parsed = ex.finish(raw, ref_dt)
    tasks = parsed.tasks
    total = time.perf_counter() - t0
    return Result(language_detected=parsed.language_detected, transcript="", tasks=tasks, reference_time=ref_dt.isoformat(),
                  timings={"audio_s": round(len(wav) / audio.SAMPLE_RATE, 1), "total": round(total, 2),
                           "peak_vram_gb": round(model.peak_vram_gb(), 2)})
