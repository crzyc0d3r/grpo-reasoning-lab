"""Deterministic reward functions for GRPO reasoning fine-tuning.

GRPO ("Group Relative Policy Optimization") needs neither a learned reward model
nor human labels. Instead we score each sampled response with cheap, deterministic
Python functions. The trainer samples a *group* of responses per prompt, scores
them all, and turns the scores into advantages (see ``advantages.py``).

Every function returns ``list[float]`` -- one score per completion -- and is
compatible with ``trl.GRPOTrainer``, which calls reward functions with
``completions`` plus the remaining dataset columns as keyword arguments
(e.g. ``answer=[...]``). The functions also accept plain strings, so they are
trivial to unit-test without a model.

Reward design follows Unsloth's open GRPO notebooks
(https://github.com/unslothai/unsloth).
"""
from __future__ import annotations

from typing import Any, Sequence

from .format_spec import (
    REASONING_END,
    SOLUTION_END,
    SOLUTION_RE,
    SOLUTION_START,
    extract_number,
    extract_solution,
)


def _text(completion: Any) -> str:
    """Accept a raw string or a TRL conversational completion (list of dicts)."""
    if isinstance(completion, str):
        return completion
    if isinstance(completion, list) and completion:
        msg = completion[-1]
        if isinstance(msg, dict):
            return msg.get("content", "")
    if isinstance(completion, dict):
        return completion.get("content", "")
    return str(completion)


def match_format_exactly(completions: Sequence[Any], **kwargs) -> list[float]:
    """+3 when the response contains a complete reasoning + solution block."""
    return [3.0 if SOLUTION_RE.search(_text(c)) else 0.0 for c in completions]


def match_format_approximately(completions: Sequence[Any], **kwargs) -> list[float]:
    """Reward each required tag that appears exactly once; penalise otherwise.

    This gives the policy a smooth gradient toward the target format even before
    it produces a perfectly-structured answer.
    """
    scores: list[float] = []
    for c in completions:
        text = _text(c)
        score = 0.0
        for tag in (REASONING_END, SOLUTION_START, SOLUTION_END):
            score += 0.5 if text.count(tag) == 1 else -0.5
        scores.append(score)
    return scores


def check_answer(
    completions: Sequence[Any],
    answer: Sequence[str] | None = None,
    **kwargs,
) -> list[float]:
    """Grade the extracted solution against the ground-truth ``answer``.

    An exact string match earns the most; a whitespace-only difference earns a
    little less; a numerically *close* answer earns partial "proximity" credit;
    a wrong or unparseable answer is penalised.
    """
    if answer is None:
        answer = kwargs.get("answer")
    scores: list[float] = []
    for c, truth in zip(completions, answer):
        guess = extract_solution(_text(c))
        if guess is None:
            scores.append(-2.0)
            continue
        truth = str(truth)
        if guess == truth:
            score = 5.0
        elif guess.strip() == truth.strip():
            score = 3.5
        else:
            score = _proximity_score(guess, truth)
        scores.append(score)
    return scores


def _proximity_score(guess: str, truth: str) -> float:
    """Ratio-based partial credit for numerically-close answers."""
    g = extract_number(guess)
    t = extract_number(truth)
    try:
        ratio = float(g) / float(t)
    except (TypeError, ValueError, ZeroDivisionError):
        return -2.0
    if 0.9 <= ratio <= 1.1:
        return 2.0
    if 0.8 <= ratio <= 1.2:
        return 1.0
    return -1.5


def check_numbers(
    completions: Sequence[Any],
    answer: Sequence[str] | None = None,
    **kwargs,
) -> list[float]:
    """Extract the final number and reward an exact numeric match.

    Complements ``check_answer``: even when the string form differs
    (e.g. "1,000" vs "1000") the numeric value can still be graded.
    """
    if answer is None:
        answer = kwargs.get("answer")
    scores: list[float] = []
    for c, truth in zip(completions, answer):
        text = _text(c)
        guess = extract_number(extract_solution(text) or text)
        t = extract_number(str(truth))
        try:
            score = 3.5 if float(guess) == float(t) else -0.5
        except (TypeError, ValueError):
            score = -0.5
        scores.append(score)
    return scores


# The full stack, in the order it is handed to ``trl.GRPOTrainer(reward_funcs=...)``.
ALL_REWARD_FUNCS = [
    match_format_exactly,
    match_format_approximately,
    check_answer,
    check_numbers,
]
