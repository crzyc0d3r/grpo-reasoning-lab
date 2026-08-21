"""The "Group Relative" core of GRPO.

Classic PPO-style RLHF trains a separate value network (a critic) to provide the
baseline used to compute advantages. GRPO removes the critic entirely. For each
prompt it samples a *group* of G responses, scores them, and standardises the
scores *within the group*:

    A_i = (r_i - mean(r_group)) / (std(r_group) + eps)

Responses that beat their group's average get a positive advantage (their
likelihood is pushed up); below-average responses get a negative advantage (pushed
down). This module implements that computation -- the mathematical heart of the
method -- with nothing heavier than NumPy, so it can be exercised without a GPU or
a model.

Reference: DeepSeekMath / GRPO -- https://arxiv.org/abs/2402.03300
"""
from __future__ import annotations

from typing import Sequence

import numpy as np


def aggregate_rewards(reward_matrix: Sequence[Sequence[float]]) -> np.ndarray:
    """Sum several reward functions' outputs into one score per response.

    ``reward_matrix`` is shaped ``(num_reward_funcs, num_responses)``; the result
    is a 1-D array of length ``num_responses``. A 1-D input is returned unchanged.
    """
    arr = np.asarray(reward_matrix, dtype=float)
    if arr.ndim == 1:
        return arr
    return arr.sum(axis=0)


def group_relative_advantages(rewards: Sequence[float], eps: float = 1e-4) -> np.ndarray:
    """Standardise rewards within a single group (one prompt).

    Returns advantages with (approximately) zero mean. If every response scored
    identically the advantages are all ~0 -- there is nothing to learn from a
    group whose members are indistinguishable.
    """
    r = np.asarray(rewards, dtype=float)
    if r.size == 0:
        return r
    return (r - r.mean()) / (r.std() + eps)


def grouped_advantages(
    rewards: Sequence[float], group_size: int, eps: float = 1e-4
) -> np.ndarray:
    """Vectorised advantages for many prompts at once.

    ``rewards`` has length ``num_prompts * group_size`` laid out group-by-group
    (all responses for prompt 0, then prompt 1, ...). Each group is standardised
    independently and the flat result is returned in the same order.
    """
    if group_size <= 0:
        raise ValueError("group_size must be positive")
    r = np.asarray(rewards, dtype=float)
    if r.size % group_size != 0:
        raise ValueError(
            f"len(rewards)={r.size} is not divisible by group_size={group_size}"
        )
    groups = r.reshape(-1, group_size)
    means = groups.mean(axis=1, keepdims=True)
    stds = groups.std(axis=1, keepdims=True)
    adv = (groups - means) / (stds + eps)
    return adv.reshape(-1)
