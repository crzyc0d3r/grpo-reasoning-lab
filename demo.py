"""Offline demo of the GRPO scoring loop -- no model, no GPU, no network.

Given one math problem and a group of candidate responses (as if sampled from a
policy LLM), this script:

  1. runs every deterministic reward function,
  2. sums them into a total reward per candidate, and
  3. converts the totals into group-relative advantages.

This is exactly what happens inside ``trl.GRPOTrainer`` for a single prompt,
minus the actual model forward/backward pass.

Run:  python demo.py
"""
from __future__ import annotations

from grpo_reasoning import (
    aggregate_rewards,
    build_response,
    check_answer,
    check_numbers,
    group_relative_advantages,
    match_format_approximately,
    match_format_exactly,
    sample_math_problems,
)


def main() -> None:
    problem = sample_math_problems()[0]
    question = problem["question"]
    answer = problem["answer"]  # "72"

    # A group of candidate completions of varying quality, standing in for what a
    # policy model would sample for this single prompt.
    candidates = [
        build_response("48 in April, then 24 in May, so 48 + 24 = 72.", "72"),
        build_response("Half of 48 is 24. 48 + 24 = 72 clips total.", "72"),
        build_response("She sold 48 and then 24 more.", "70"),
        "Let me think... 48 + 24 = 72 but I forgot the tags.",
        build_response("I am not sure how to solve this.", "480"),
    ]
    labels = [
        "perfect",
        "perfect (reworded)",
        "formatted, close-but-wrong",
        "correct value, no format",
        "formatted, far-off",
    ]
    answers = [answer] * len(candidates)

    r_fmt_exact = match_format_exactly(candidates)
    r_fmt_approx = match_format_approximately(candidates)
    r_answer = check_answer(candidates, answer=answers)
    r_numbers = check_numbers(candidates, answer=answers)

    totals = aggregate_rewards([r_fmt_exact, r_fmt_approx, r_answer, r_numbers])
    advantages = group_relative_advantages(totals)

    print(f"Question: {question}")
    print(f"Ground-truth answer: {answer}\n")
    header = (
        f"{'candidate':<28}{'fmt=':>6}{'fmt~':>7}{'ans':>7}"
        f"{'num':>7}{'total':>8}{'adv':>8}"
    )
    print(header)
    print("-" * len(header))
    for i, label in enumerate(labels):
        print(
            f"{label:<28}{r_fmt_exact[i]:>6.1f}{r_fmt_approx[i]:>7.1f}"
            f"{r_answer[i]:>7.1f}{r_numbers[i]:>7.1f}"
            f"{totals[i]:>8.1f}{advantages[i]:>8.2f}"
        )

    print("\nadv > 0  -> GRPO pushes the policy toward this response.")
    print("adv < 0  -> GRPO pushes the policy away from it.")
    print(
        f"(group mean total reward = {totals.mean():.2f}; advantages are these "
        f"totals standardised within the group.)"
    )


if __name__ == "__main__":
    main()
