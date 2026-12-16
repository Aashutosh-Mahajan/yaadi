"""Reference times must use the same calendar day as Yaadi's IST deadlines."""
from datetime import datetime

from yaadi import dates
from yaadi.schema import Task

UTC_REF = datetime.fromisoformat("2026-10-20T20:00:00+00:00")  # Wednesday in India


def test_reference_crosses_midnight_in_india():
    assert dates.parse_ref(UTC_REF.isoformat()).isoformat() == "2026-10-21T01:30:00+05:30"


def test_calendar_uses_local_day():
    assert dates.calendar_table(UTC_REF, days=1) == "day 0: Wednesday 2026-10-21 (today)"


def test_tomorrow_preserves_local_clock():
    task = Task(title="Call", due="2026-10-21T10:00:00+05:30", due_precision="datetime", cue="tomorrow")
    assert dates.resolve_task(task, UTC_REF).due == "2026-10-22T10:00:00+05:30"


def test_past_deadline_is_flagged():
    task = Task(title="Pay bill", due="2026-10-20", due_precision="date")
    resolved = dates.resolve_task(task, UTC_REF)
    assert resolved.low_confidence


def test_naive_reference_is_already_local():
    assert dates.parse_ref("2026-10-20T20:00:00").isoformat() == "2026-10-20T20:00:00+05:30"
