from yaadi import extract


def test_repeated_cue_uses_matching_task_clause():
    text = "Call Maya tomorrow and meet Rahul tomorrow"
    assert extract.clause_for(text, "tomorrow", "Meet Rahul", ["Rahul"]) == "meet Rahul tomorrow"
