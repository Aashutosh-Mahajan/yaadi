from yaadi import dates
from yaadi.schema import Task

REF = dates.parse_ref("2026-10-20T15:30:00")


def test_hindi_word_fragment_does_not_override_weekday():
    for quote in ("कला की किताब शुक्रवार तक", "आजादी पर लेख शुक्रवार तक"):
        task = Task(title="Read", source_quote=quote, due="2026-10-23", due_precision="date")
        assert dates.resolve_task(task, REF).due.startswith("2026-10-23")
    assert dates._fixed_offset("आज।") == 0
    assert dates._ambiguous_offset("कल सुबह") == 1
