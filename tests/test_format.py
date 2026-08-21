from grpo_reasoning.format_spec import (
    REASONING_END,
    REASONING_START,
    SOLUTION_END,
    SOLUTION_START,
    SYSTEM_PROMPT,
    build_response,
    extract_number,
    extract_solution,
)


def test_system_prompt_mentions_all_tags():
    for tag in (REASONING_START, REASONING_END, SOLUTION_START, SOLUTION_END):
        assert tag in SYSTEM_PROMPT


def test_extract_solution_roundtrip():
    resp = build_response("some working out", "42")
    assert extract_solution(resp) == "42"


def test_extract_solution_from_bare_solution_block():
    # Reasoning tags missing, but the solution block is present.
    assert extract_solution(f"{SOLUTION_START}7{SOLUTION_END}") == "7"


def test_extract_solution_missing_returns_none():
    assert extract_solution("no tags here, just prose") is None


def test_extract_number_variants():
    assert extract_number("the answer is 1,234 dollars") == "1234"
    assert extract_number("it is -5 below zero") == "-5"
    assert extract_number("about 3.14 pies") == "3.14"
    assert extract_number("no digits at all") is None
    assert extract_number(None) is None
