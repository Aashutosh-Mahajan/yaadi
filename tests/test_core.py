"""Model-free tests: python -m pytest tests  (or: python tests/test_core.py)."""
from datetime import datetime
from zoneinfo import ZoneInfo

import numpy as np

from yaadi import audio, dates, export, extract
from yaadi.schema import Task

IST = ZoneInfo("Asia/Kolkata")
REF = datetime(2026, 10, 20, 15, 30, tzinfo=IST)  # a Tuesday


def task(**kw):
    base = dict(title="x", due=None, due_precision="none", people=[], source_quote="", low_confidence=False)
    base.update(kw)
    return Task(**base)


def test_prompt_uses_ist_for_reference_and_calendar():
    ref = datetime.fromisoformat("2026-10-20T20:00:00+00:00")
    prompt = extract.build_messages("Call Mom", ref)[0]["content"]
    assert "2026-10-21T01:30:00+05:30 (Wednesday)" in prompt
    assert "day 0: Wednesday 2026-10-21 (today)" in prompt


def test_day_offset_can_cross_back_into_previous_year():
    ref = datetime.fromisoformat("2027-01-01T01:00:00+09:00")
    ext = extract.finish("english\nCall Mom | 0 | 22:00 | - | -", ref)
    assert ext.tasks[0].due == "2026-12-31T22:00:00+05:30"


def test_tomorrow_overrides_wrong_model_date():
    t = dates.resolve_task(task(due="2026-10-25T10:00:00+05:30", due_precision="datetime",
                                source_quote="kal subah 10 baje" + " tomorrow"), REF)
    assert t.due.startswith("2026-10-21T10:00:00")


def test_kal_past_reading_flagged():
    t = dates.resolve_task(task(due="2026-10-19T00:00:00+05:30", due_precision="date", source_quote="kal report"), REF)
    assert t.low_confidence and t.due.startswith("2026-10-19")


def test_kal_wild_date_snaps_to_future_and_flags():
    t = dates.resolve_task(task(due="2026-11-30T00:00:00+05:30", due_precision="date", source_quote="kal tak"), REF)
    assert t.due.startswith("2026-10-21") and t.low_confidence


def test_weekday_next_occurrence():
    t = dates.resolve_task(task(due="2026-10-01T09:00:00+05:30", due_precision="datetime",
                                source_quote="next Monday at 9"), REF)
    assert t.due.startswith("2026-10-26T09:00")


def test_date_precision_midnight_and_past_flag():
    t = dates.resolve_task(task(due="2026-10-10T13:00:00+05:30", due_precision="date", source_quote="submit"), REF)
    assert t.due.endswith("T00:00:00+05:30") and t.low_confidence


def test_unparseable_due_dropped():
    t = dates.resolve_task(task(due="soon", due_precision="datetime"), REF)
    assert t.due is None and t.due_precision == "none" and t.low_confidence


def test_marathi_udya():
    t = dates.resolve_task(task(due="2026-10-22T18:00:00+05:30", due_precision="datetime",
                                source_quote="उद्या संध्याकाळी सहा वाजता"), REF)
    assert t.due.startswith("2026-10-21T18:00")


def test_indic_weekdays():
    cases = [("शुक्रवारपर्यंत लाईट बिल भर", "2026-10-23"), ("रविवारी सकाळी नऊ वाजता", "2026-10-25"),
             ("सोमवार तक किराया देना है", "2026-10-26"), ("Saturday ko mummy ko phone", "2026-10-24"),
             ("Friday tak electricity bill", "2026-10-23"), ("guruvar ko exam", "2026-10-22"),
             ("फ्राइडे तक इलेक्ट्रिसिटी बिल भर देना", "2026-10-23")]
    for quote, want in cases:
        t = dates.resolve_task(task(due="2026-10-27T00:00:00+05:30", due_precision="date", source_quote=quote), REF)
        assert t.due.startswith(want), (quote, t.due)


def test_calendar_table():
    cal = dates.calendar_table(REF)
    assert "Tuesday 2026-10-20 (today)" in cal and "Friday 2026-10-23" in cal and cal.count("\n") == 14


def test_ics_shapes():
    ics = export.to_ics([
        task(title="Timed, with; chars", due="2026-10-21T10:00:00+05:30", due_precision="datetime", people=["Parth"]),
        task(title="All day", due="2026-10-22T00:00:00+05:30", due_precision="date"),
        task(title="No date"),
    ])
    assert "DTSTART:20261021T043000Z" in ics  # 10:00 IST = 04:30 UTC
    assert "DTSTART;VALUE=DATE:20261022" in ics and "DTEND;VALUE=DATE:20261023" in ics
    assert "BEGIN:VTODO" in ics and "Timed\\, with\\; chars" in ics
    assert all(len(l.encode()) <= 75 for l in ics.split("\r\n"))


def test_ics_folds_long_utf8():
    ics = export.to_ics([task(title="य" * 80, due="2026-10-21T10:00:00+05:30", due_precision="datetime")])
    lines = ics.split("\r\n")
    assert all(len(l.encode()) <= 75 for l in lines)
    unfolded = "".join(l[1:] if l.startswith(" ") else "\n" + l for l in lines)
    assert "य" * 80 in unfolded


def test_chunking_respects_limit_and_cuts_in_pause():
    sr = audio.SAMPLE_RATE
    rng = np.random.default_rng(0)
    sig = rng.normal(0, 0.2, sr * 70).astype("float32")
    sig[int(26 * sr):int(26.5 * sr)] = 0  # a pause inside the search window
    chunks = audio.chunk_audio(sig)
    assert all(len(c) <= 28 * sr for c in chunks)
    assert sum(len(c) for c in chunks) >= len(sig) - sr
    assert 26 * sr <= len(chunks[0]) <= 26.5 * sr + 1000


def test_short_audio_single_chunk():
    assert len(audio.chunk_audio(np.zeros(16000 * 5, dtype="float32"))) == 1


def test_compact_expand_dates_precision_and_quotes():
    raw = ("```\nHinglish\nSend notes to Neha | 1 | 08:00 | Neha | kal subah 8 baje\n"
           "Submit record | 2 | - | - | parso tak\nBuy gift | - | - | Riya | -\n```")
    transcript = "kal subah 8 baje Neha ko notes bhej dena, aur parso tak chemistry record submit karna hai, Riya ke liye gift lena"
    ext = extract.finish(raw, REF, transcript)
    a, b, c = ext.tasks
    assert ext.language_detected == "hinglish"
    assert a.due == "2026-10-21T08:00:00+05:30" and a.due_precision == "datetime" and a.people == ["Neha"]
    assert a.source_quote == "kal subah 8 baje Neha ko notes bhej dena"
    assert b.due == "2026-10-22T00:00:00+05:30" and b.due_precision == "date" and "parso tak" in b.source_quote
    assert c.due is None and c.due_precision == "none" and "Riya" in c.source_quote


def test_compact_weekday_resolver_overrides_model_day():
    # model said day 7 for "Friday"; the deterministic layer snaps to the real Friday (day 3)
    ext = extract.finish("hindi\nPay bill | 7 | - | - | फ्राइडे तक", REF, "फ्राइडे तक बिल भर देना")
    assert ext.tasks[0].due.startswith("2026-10-23")


def test_compact_flag_and_time_without_day():
    ext = extract.finish("english\nCall | - | 17:00 | - | at 5 | ?\nRun | 1 | 09:30 | - | -", REF)
    assert ext.tasks[0].low_confidence and ext.tasks[0].due.startswith("2026-10-20T17:00")
    assert not ext.tasks[1].low_confidence


def test_multiple_people_devanagari_and_no_tasks():
    ext = extract.finish("marathi\nMeet friends | 3 | 18:00 | राहुल; Sneha | शुक्रवारी सहा वाजता", REF)
    assert ext.tasks[0].people == ["राहुल", "Sneha"]
    assert extract.finish("english", REF).tasks == []


def test_invalid_output_raises_valueerror_for_retry():
    import pytest
    for bad in ("english\nonly title", "english\nt | tomorrow | - | - | x", "english\nt | 1 | 8am | - | x",
                "english\nt | 1 | 8:00", "", "just prose, no pipes\nmore prose"):
        with pytest.raises(ValueError):  # pydantic ValidationError subclasses ValueError
            extract.finish(bad, REF)


def test_dedupe_same_title_same_day():
    ext = extract.finish("english\nCall Mom | 1 | 10:00 | - | -\ncall mom | 1 | 11:00 | - | -", REF)
    assert len(ext.tasks) == 1


def test_missing_trailing_cue_is_tolerated():
    # seen from E2B: "Return book | 0 | - | - | ?" (cue dropped, unsure flag kept)
    ext = extract.finish("marathi\nReturn book to library | 0 | - | - | ?\nCall Dad | 1 | 10:00 | -", REF)
    assert [t.title for t in ext.tasks] == ["Return book to library", "Call Dad"]
    assert ext.tasks[0].low_confidence and ext.tasks[0].due.startswith("2026-10-20")


def test_cue_beats_neighbouring_words_in_quote():
    # unpunctuated Devanagari: the quote spans two tasks; only the cue may drive date resolution
    transcript = "कल सुबह 9 बजे डेंटिस्ट को कॉल करना है गुरुवार तक इकोनॉमिक्स का असाइनमेंट सबमिट करना है"
    ext = extract.finish("hindi\nSubmit economics assignment | 2 | - | - | गुरुवार तक", REF, transcript)
    t = ext.tasks[0]
    assert t.due.startswith("2026-10-22")  # Thursday, not "kal" from the previous task
    assert t.source_quote == "गुरुवार तक इकोनॉमिक्स का असाइनमेंट सबमिट करना है"


def test_quote_window_trims_long_unpunctuated_clause():
    long = "आज शाम 6 बजे जिम जाना है कल रात 8 बजे मम्मी को फोन करना है नेक्स्ट मंडे सुबह 11 बजे रिज्यूम जमा करना है और भी बहुत कुछ करना है"
    q = extract.clause_for(long, "कल रात 8 बजे", "Call mom", [])
    assert q.startswith("कल रात 8 बजे") and q.endswith("करना है") and "जिम" not in q


def test_cue_not_exported_in_json():
    ext = extract.finish("english\nCall Mom | 1 | 10:00 | - | tomorrow at 10", REF, "call mom tomorrow at 10")
    assert "cue" not in ext.tasks[0].model_dump()


if __name__ == "__main__":
    import sys

    import pytest

    sys.exit(pytest.main([__file__, "-q"]))
