from grpo_reasoning.format_spec import build_response
from grpo_reasoning.rewards import (
    check_answer,
    check_numbers,
    match_format_approximately,
    match_format_exactly,
)

GOOD = build_response("work", "72")
BAD_FORMAT = "just 72 without any tags"


def test_format_exact_rewards_good_and_bad():
    assert match_format_exactly([GOOD]) == [3.0]
    assert match_format_exactly([BAD_FORMAT]) == [0.0]


def test_format_approx_prefers_good():
    good = match_format_approximately([GOOD])[0]
    bad = match_format_approximately([BAD_FORMAT])[0]
    assert good > bad
    assert good == 1.5  # three required tags, each present exactly once


def test_check_answer_exact_beats_wrong():
    correct = check_answer([GOOD], answer=["72"])[0]
    wrong = check_answer([build_response("work", "999")], answer=["72"])[0]
    assert correct == 5.0
    assert wrong < correct


def test_check_answer_proximity_partial_credit():
    close = check_answer([build_response("work", "70")], answer=["72"])[0]
    far = check_answer([build_response("work", "999")], answer=["72"])[0]
    assert close > far  # a numerically closer answer earns more


def test_check_answer_missing_solution_penalised():
    assert check_answer([BAD_FORMAT], answer=["72"])[0] == -2.0


def test_check_numbers_exact_match():
    assert check_numbers([GOOD], answer=["72"])[0] == 3.5
    assert check_numbers([build_response("work", "13")], answer=["72"])[0] == -0.5


def test_check_numbers_ignores_comma_formatting():
    resp = build_response("work", "1,000")
    assert check_numbers([resp], answer=["1000"])[0] == 3.5


def test_rewards_accept_conversational_format():
    # TRL passes completions as a list of chat-message dicts.
    conv = [{"role": "assistant", "content": GOOD}]
    assert match_format_exactly([conv]) == [3.0]
    assert check_answer([conv], answer=["72"])[0] == 5.0


def test_rewards_read_answer_from_kwargs():
    # TRL passes dataset columns (like ``answer``) as keyword arguments.
    assert check_answer([GOOD], **{"answer": ["72"]})[0] == 5.0
