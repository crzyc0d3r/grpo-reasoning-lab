"""grpo-reasoning-lab.

Deterministic reward functions and group-relative advantages for reinforcement
fine-tuning (GRPO) of a reasoning LLM. The reward + advantage machinery here is
pure Python / NumPy and runs with no model, GPU, or network -- the same functions
plug directly into ``trl.GRPOTrainer`` for real training (see ``train.py``).
"""
from .advantages import (
    aggregate_rewards,
    group_relative_advantages,
    grouped_advantages,
)
from .dataset import build_prompt, format_example, sample_math_problems
from .format_spec import (
    SYSTEM_PROMPT,
    build_response,
    extract_number,
    extract_solution,
)
from .rewards import (
    ALL_REWARD_FUNCS,
    check_answer,
    check_numbers,
    match_format_approximately,
    match_format_exactly,
)

__all__ = [
    # format
    "SYSTEM_PROMPT",
    "build_response",
    "extract_solution",
    "extract_number",
    # rewards
    "match_format_exactly",
    "match_format_approximately",
    "check_answer",
    "check_numbers",
    "ALL_REWARD_FUNCS",
    # advantages
    "aggregate_rewards",
    "group_relative_advantages",
    "grouped_advantages",
    # data
    "sample_math_problems",
    "build_prompt",
    "format_example",
]
