import pytest

from yaadi import dates, extract

REF = dates.parse_ref("2026-10-20T15:30:00")


def test_impossible_clock_is_rejected_instead_of_clamped():
    for day, clock in (("1", "24:00"), ("-", "09:60")):
        with pytest.raises(ValueError):
            extract.finish(f"english\nCall | {day} | {clock} | - | -", REF)
    assert extract.finish("english\nCall | 1 | 23:59 | - | -", REF).tasks[0].due.endswith("23:59:00+05:30")
