from yaadi import dates, extract

REF = dates.parse_ref("2026-10-20T15:30:00")


def test_retry_requests_the_format_that_the_parser_accepts(monkeypatch):
    calls = []

    def generate(messages, **kwargs):
        calls.append(messages)
        return "english\nBad line" if len(calls) == 1 else "english\nCall | 1 | - | - | tomorrow"

    monkeypatch.setattr(extract.model, "generate", generate)
    assert extract.extract("Call tomorrow", REF).tasks[0].title == "Call"
    instruction = calls[1][-1]["content"].lower()
    assert "pipe" in instruction and "json" not in instruction
