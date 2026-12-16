from yaadi import export
from yaadi.schema import Task


def test_calendar_escapes_windows_and_legacy_line_breaks():
    task = Task(title="Call\r\nMaya", source_quote="One\rTwo\nThree")
    calendar = export.to_ics([task])
    assert "SUMMARY:Call\\nMaya\r\n" in calendar
    assert "DESCRIPTION:Said: One\\nTwo\\nThree\r\n" in calendar
    assert "\r" not in calendar.replace("\r\n", "")
