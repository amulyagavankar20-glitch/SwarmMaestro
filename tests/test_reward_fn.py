from digital_twin.state_builder import StateBuilder, StateSnapshot
from reward.reward_fn import RewardFn

from common.config import load_cfg


def test_reward_formula():
    reward_cfg = load_cfg("reward.yaml")
    rf = RewardFn(reward_cfg)
    lambda_queue = reward_cfg.lambda_queue
    rf.reset()
    first = StateSnapshot([5, 3, 2, 4], 0, 0.0, 70.0, 14)
    r1 = rf.compute(first)
    assert r1 == pytest_approx(-lambda_queue * sum([5, 3, 2, 4]))
    second = StateSnapshot([6, 4, 3, 5], 0, 5.0, 100.0, 18)
    r2 = rf.compute(second)
    delta = 100.0 - 70.0
    assert r2 == pytest_approx(-delta - lambda_queue * sum([6, 4, 3, 5]))


def test_reward_decreasing_wait_is_positive():
    rf = RewardFn(load_cfg("reward.yaml"))
    rf.reset()
    rf.compute(StateSnapshot([10, 10, 10, 10], 0, 0.0, 200.0, 40))
    r2 = rf.compute(StateSnapshot([2, 2, 2, 2], 0, 5.0, 120.0, 8))
    assert r2 > 0


def test_state_vector_dimensions_and_normalization():
    sumo_cfg = load_cfg("sumo.yaml")
    sb = StateBuilder(sumo_cfg)
    snap = StateSnapshot([10, 20, 30, 40], 1, 30.0, 100.0, 100)
    vec = sb.build_state(snap)
    assert vec.shape == (7,)
    assert vec[0] == pytest_approx(10.0 / 20.0)
    assert vec[1] == pytest_approx(1.0)
    assert vec[2] == pytest_approx(1.0)
    assert vec[3] == pytest_approx(1.0)
    assert vec[4] == pytest_approx(1.0)
    assert vec[5] == pytest_approx(30.0 / 60.0)
    assert vec[6] == 0.0


def pytest_approx(value):
    from pytest import approx

    return approx(value)