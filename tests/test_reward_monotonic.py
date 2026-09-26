"""Regression tests for the cumulative waiting time accumulator.

architecture.md section 5.4 defines the reward as

    r_t = -(delta cumulative waiting time across approaches) - lambda * queue_sum

which requires "cumulative waiting time" to be monotonically
non-decreasing. The original implementation summed ``edge.getWaitingTime()``
across the approach edges and differenced that sum directly. But
``getWaitingTime`` is not cumulative: it is the waiting time summed over the
vehicles *currently* on the edge, so it drops whenever a queue discharges.
That produced large spurious positive rewards for vehicles leaving the
network, which is not a function of the signal decision.

These tests pin down the two invariants that matter:

1. the accumulator never decreases, and
2. the resulting reward is never positive.

Invariant 2 follows from ``r = -delta - lambda * queue_sum`` with
``delta >= 0``, ``queue_sum >= 0`` and ``lambda > 0``, so any positive reward
means the accumulator went backwards.
"""

import numpy as np
import pytest

from common.config import load_cfg
from common.traci_access import set_traci
from digital_twin.state_builder import StateBuilder, StateSnapshot
from reward.reward_fn import RewardFn


class DischargeEdge:
    """Waiting time that climbs, then collapses as a queue discharges.

    Only the first approach edge varies over time; the rest report a constant
    zero. Keeping a single varying edge makes the expected arithmetic in the
    tests a plain single-edge sum, and mirrors the real case where one
    approach is discharging while the others are quiet.
    """

    def __init__(self, series, constant_edges=()):
        self.series = list(series)
        self.constant = dict.fromkeys(constant_edges, 0.0)
        self.i = 0

    def getLastStepHaltingNumber(self, edge_id):
        # Keep a non-zero queue so the queue penalty term is always active.
        return 2.0

    def getWaitingTime(self, edge_id):
        if edge_id in self.constant:
            return 0.0
        value = self.series[min(self.i, len(self.series) - 1)]
        self.i += 1
        return value


class DischargeTraci:
    def __init__(self, series, approach_edges):
        self.edge = DischargeEdge(series, constant_edges=approach_edges[1:])


def test_accumulator_never_decreases_when_queue_discharges():
    """A falling per-edge waiting time must not walk the accumulator back."""
    scfg = load_cfg("sumo.yaml")
    # Per-edge waiting climbs, then collapses as the queue clears.
    series = [10.0, 20.0, 30.0, 5.0, 1.0, 25.0, 2.0]
    set_traci(DischargeTraci(series, list(scfg.state.approach_edges)))

    sb = StateBuilder(scfg)
    sb.reset()

    seen = []
    for _ in series:
        seen.append(sb.snapshot(phase_idx=0, elapsed_phase=0.0).cumulative_waiting_time)

    # The raw series is not monotonic; the accumulator must be.
    assert series != sorted(series), "test fixture should be non-monotonic"
    for prev, cur in zip(seen, seen[1:]):
        assert cur >= prev - 1e-9, f"accumulator went backwards: {seen}"


def test_accumulator_equals_sum_of_positive_increases():
    """The accumulator is exactly the sum of positive per-edge increases."""
    scfg = load_cfg("sumo.yaml")
    series = [10.0, 20.0, 30.0, 5.0, 1.0, 25.0, 2.0]
    set_traci(DischargeTraci(series, list(scfg.state.approach_edges)))

    sb = StateBuilder(scfg)
    sb.reset()

    expected = 0.0
    prev = 0.0
    for value in series:
        if value > prev:
            expected += value - prev
        prev = value
        got = sb.snapshot(phase_idx=0, elapsed_phase=0.0).cumulative_waiting_time
        assert got == pytest.approx(expected)


def test_reward_is_never_positive_under_queue_discharge():
    """The core invariant: a pure-cost reward cannot go positive."""
    scfg = load_cfg("sumo.yaml")
    rcfg = load_cfg("reward.yaml")
    series = [10.0, 20.0, 30.0, 5.0, 1.0, 25.0, 2.0, 40.0, 0.0, 12.0]
    set_traci(DischargeTraci(series, list(scfg.state.approach_edges)))

    sb = StateBuilder(scfg)
    sb.reset()
    rf = RewardFn(rcfg)
    rf.reset()

    rewards = []
    for _ in series:
        snap = sb.snapshot(phase_idx=0, elapsed_phase=0.0)
        rewards.append(rf.compute(snap))

    assert all(r <= 1e-9 for r in rewards), f"positive reward leaked through: {rewards}"


def test_reset_zeroes_the_accumulator():
    """A new episode must not inherit the previous episode's waiting.

    After a reset the accumulator restarts from zero, so the next snapshot
    reports only the waiting observed since the reset (the edge's current
    value) rather than the running total from the previous episode.
    """
    scfg = load_cfg("sumo.yaml")
    series = [5.0, 6.0, 7.0]
    set_traci(DischargeTraci(series, list(scfg.state.approach_edges)))

    sb = StateBuilder(scfg)
    sb.reset()
    sb.snapshot(phase_idx=0, elapsed_phase=0.0)
    before = sb.snapshot(phase_idx=0, elapsed_phase=0.0).cumulative_waiting_time
    assert before == pytest.approx(6.0)  # 5.0 then +1.0

    sb.reset()
    fresh = sb.snapshot(phase_idx=0, elapsed_phase=0.0).cumulative_waiting_time
    # Edge now reports 7.0 and the previous value is treated as 0, so the
    # accumulator holds 7.0 rather than carrying over the 6.0 from before.
    assert fresh == pytest.approx(series[-1])
    assert fresh != pytest.approx(before)


def test_state_vector_still_seven_dimensions():
    """Guard the frozen 7-dim interface (architecture.md section 5.1)."""
    scfg = load_cfg("sumo.yaml")
    set_traci(DischargeTraci([1.0], list(scfg.state.approach_edges)))
    sb = StateBuilder(scfg)
    sb.reset()

    state = sb.build_state(sb.snapshot(phase_idx=0, elapsed_phase=0.0))
    assert isinstance(state, np.ndarray)
    assert state.shape == (7,)
    assert state.dtype == np.float32
