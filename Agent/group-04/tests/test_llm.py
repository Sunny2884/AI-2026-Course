from literature_agent.llm import _first_json


def test_first_json_ignores_repeated_trailing_object():
    assert _first_json('{"a": 1}\n{"a": 2}') == {"a": 1}


def test_first_json_accepts_fenced_prefix():
    assert _first_json('```json\n[1, 2]\n```') == [1, 2]
