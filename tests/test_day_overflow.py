import pytest

from yaadi import dates, extract

REF = dates.parse_ref("2026-10-20T15:30:00")


def test_unrepresentable_day_can_be_retried():
    with pytest.raises(ValueError):
        extract.finish("english\nCall | 999999999999 | - | - | -", REF)
