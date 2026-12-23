"""Expected-answer checks and the cold-start flag (`results-and-history`)."""

import json

import pytest

from mrp import scoring


def test_contains_check_passes() -> None:
    assert scoring.check({"contains": "391"}, "17 * 23 = 391") == "pass"


def test_regex_check_fails() -> None:
    assert scoring.check({"regex": r"(?i)\bcanberra\b"}, "Sydney") == "fail"


def test_regex_is_searched_not_matched() -> None:
    assert scoring.check({"regex": r"(?i)\bcanberra\b"}, "The capital is Canberra.") == "pass"


@pytest.mark.parametrize(
    ("answer", "expected"),
    [("17:15", "pass"), ("  17:15\n", "pass"), ("It arrives at 17:15.", "fail")],
)
def test_exact_check_ignores_surrounding_whitespace_only(answer: str, expected: str) -> None:
    assert scoring.check({"exact": "17:15"}, answer) == expected


def test_contains_is_case_sensitive() -> None:
    assert scoring.check({"contains": "Canberra"}, "canberra") == "fail"


def test_stored_json_is_accepted() -> None:
    assert scoring.check(json.dumps({"contains": "391"}), "391") == "pass"


def test_no_expect_gives_no_result() -> None:
    assert scoring.check(None, "anything") is None


def test_no_answer_gives_no_result() -> None:
    assert scoring.check({"contains": "391"}, None) is None


def test_json_format_regex_of_the_examples() -> None:
    rule = {"regex": r'"age"\s*:\s*31\b'}
    assert scoring.check(rule, '{"name": "Anna", "age": 31}') == "pass"
    assert scoring.check(rule, '{"name": "Anna", "age": "31 years"}') == "fail"
    assert scoring.check(rule, '{"name": "Anna", "age": 310}') == "fail"


@pytest.mark.parametrize(
    ("load_ms", "cold"),
    [(48_000.0, True), (1000.0, True), (999.9, False), (12.5, False), (None, None)],
)
def test_cold_start_threshold(load_ms: float | None, cold: bool | None) -> None:
    assert scoring.is_cold_start(load_ms) is cold
