import numpy as np
import pytest

from grpo_reasoning.advantages import (
    aggregate_rewards,
    group_relative_advantages,
    grouped_advantages,
)


def test_aggregate_sums_reward_funcs():
    matrix = [[1.0, 2.0, 3.0], [0.5, 0.5, 0.5]]
    out = aggregate_rewards(matrix)
    assert list(out) == [1.5, 2.5, 3.5]


def test_aggregate_passthrough_1d():
    out = aggregate_rewards([1.0, 2.0, 3.0])
    assert list(out) == [1.0, 2.0, 3.0]


def test_advantages_zero_mean():
    adv = group_relative_advantages([1.0, 2.0, 3.0, 4.0])
    assert abs(float(np.mean(adv))) < 1e-6


def test_advantages_rank_matches_reward():
    adv = group_relative_advantages([10.0, 0.0, 5.0])
    assert adv[0] > adv[2] > adv[1]


def test_identical_rewards_give_zero_advantage():
    adv = group_relative_advantages([2.0, 2.0, 2.0])
    assert np.allclose(adv, 0.0)


def test_empty_group_is_safe():
    adv = group_relative_advantages([])
    assert adv.size == 0


def test_grouped_advantages_shape_and_independence():
    # Two groups of size 2; each standardised on its own.
    rewards = [1.0, 3.0, 10.0, 20.0]
    adv = grouped_advantages(rewards, group_size=2)
    assert adv.shape == (4,)
    assert adv[1] > adv[0]  # within group 0, the second response is better
    assert adv[3] > adv[2]  # within group 1, the second response is better
    # Both groups have the same internal spread pattern once standardised
    # (identical up to the tiny eps stabiliser, which scales with group std).
    assert np.allclose(adv[:2], adv[2:], atol=1e-3)


def test_grouped_advantages_validates_divisibility():
    with pytest.raises(ValueError):
        grouped_advantages([1.0, 2.0, 3.0], group_size=2)


def test_grouped_advantages_rejects_bad_group_size():
    with pytest.raises(ValueError):
        grouped_advantages([1.0, 2.0], group_size=0)
