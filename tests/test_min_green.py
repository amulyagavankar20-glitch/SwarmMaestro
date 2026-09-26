"""Regression tests for the minimum-green interlock.

The first full evaluation of this project produced a spectacular but bogus
result: the DQN scored 1.77s mean wait on the heavy profile against the static
baseline's 29.58s, apparently a 94% improvement. Probing the policy showed it
was switching phase on 359 of 360 decisions, alternating 1010...

The cause was that nothing stopped it. Mean delay at a fixed-time signal is
dominated by red-wait time, roughly half the cycle, so the fastest legal
policy simply minimised the cycle and flickered. A hand-written fixed 5s/5s
program scored 1.72s on the same profile, beating the trained agent, which
means the benchmark could not distinguish reinforcement learning from a
hardcoded constant.

A minimum green is the constraint real signals are subject to and the one that
removes the degenerate optimum, so configs/sumo.yaml now carries
traffic_light.min_green_seconds. It is an interlock on the action, not a change
to the action space: section 5.2 still offers only {keep, switch}, and a switch
requested inside the interlock is refused exactly as a real controller would
refuse it.

The invariant pinned here is that no phase may ever be cut short.
"""

import pytest

from common.config import load_cfg
from env.traci_env import TraciEnv


def _make_env(sim_seconds=120.0):
    scfg = load_cfg("sumo.yaml")
    rcfg = load_cfg("reward.yaml")
    env = TraciEnv(scfg, rcfg)
    env.sim_end = sim_seconds
    return env, scfg


def _run_always_switch(env, n_decisions):
    """Hammer the interlock with a switch request every single decision.

    Returns the list of (sim_time, phase) observed after each step, which is
    what the minimum-green invariant is checked against.
    """
    env.reset(seed=0, demand_profile="light", passive=False)
    trace = []
    for _ in range(n_decisions):
        _, _, _, info = env.step(1)
        trace.append((info["sim_time"], info["phase"], info["switch_blocked"]))
    return trace


def test_switch_is_refused_before_minimum_green():
    """A switch inside the interlock must not change the light."""
    env, scfg = _make_env()
    min_green = float(scfg.traffic_light.min_green_seconds)
    interval = float(scfg.sim.step_length_seconds) * int(scfg.decision.interval_steps)
    assert min_green > interval, "fixture needs min green longer than one decision"

    env.reset(seed=0, demand_profile="light", passive=False)
    start_phase = env.logical_phase
    _, _, _, info = env.step(1)

    assert env.logical_phase == start_phase, "light switched inside the interlock"
    assert info["switch_blocked"] is True
    env.close()


def test_switch_is_honoured_once_minimum_green_has_elapsed():
    """The interlock must not block forever."""
    env, scfg = _make_env()
    min_green = float(scfg.traffic_light.min_green_seconds)
    interval = float(scfg.sim.step_length_seconds) * int(scfg.decision.interval_steps)
    n = int(min_green / interval) + 1

    env.reset(seed=0, demand_profile="light", passive=False)
    start_phase = env.logical_phase
    blocked = None
    for _ in range(n):
        _, _, _, info = env.step(1)
        blocked = info["switch_blocked"]
        if not blocked:
            break

    assert blocked is False, f"switch still refused after {n} decisions"
    assert env.logical_phase == 1 - start_phase
    env.close()


def test_no_phase_is_ever_cut_short_under_maximum_switching():
    """The core invariant, checked on the worst possible policy.

    This is the test that would have caught the flicker. Every phase the
    environment actually served must have lasted at least min_green_seconds,
    measured on the environment's own clock.
    """
    env, scfg = _make_env(sim_seconds=600.0)
    min_green = float(scfg.traffic_light.min_green_seconds)

    trace = _run_always_switch(env, 100)
    env.close()

    changes = [i for i in range(1, len(trace)) if trace[i][1] != trace[i - 1][1]]
    assert changes, "fixture should actually switch at least once"

    previous = 0.0
    for i in changes:
        start, end = trace[i - 1][0], trace[i][0]
        served = end - previous
        assert served >= min_green - 1e-6, (
            f"phase served {served:.1f}s, below the {min_green:.1f}s minimum"
        )
        previous = start

    switches_per_100 = len(changes) / len(trace) * 100
    assert switches_per_100 < 100, "policy is still flickering every decision"


def test_interlock_rearms_after_a_successful_switch():
    """A switch must not buy the agent a second immediate switch."""
    env, scfg = _make_env()
    min_green = float(scfg.traffic_light.min_green_seconds)
    interval = float(scfg.sim.step_length_seconds) * int(scfg.decision.interval_steps)

    env.reset(seed=0, demand_profile="light", passive=False)
    for _ in range(int(min_green / interval) + 1):
        env.step(1)
    assert env.logical_phase == 1

    _, _, _, info = env.step(1)
    assert info["switch_blocked"] is True, "interlock did not re-arm after switching"
    assert env.logical_phase == 1
    env.close()


def test_passive_baseline_never_switches():
    """The static arm runs the baked 30s/30s program and must be untouched.

    The baked program already satisfies the minimum green, so the interlock
    has nothing to do here. This guards against the interlock leaking into the
    passive path and silently corrupting the baseline arm.
    """
    env, _ = _make_env()
    env.reset(seed=0, demand_profile="light", passive=True)
    for _ in range(20):
        _, _, _, info = env.step(1)
        assert env.logical_phase == 0, "passive run changed the light"
        assert info["switch_blocked"] is False
    env.close()


def test_minimum_green_is_configured():
    """Guard the config value itself.

    10s is the standard minimum green; a much smaller value would re-admit the
    degenerate low-cycle policy this interlock exists to remove.
    """
    scfg = load_cfg("sumo.yaml")
    min_green = float(scfg.traffic_light.min_green_seconds)
    interval = float(scfg.sim.step_length_seconds) * int(scfg.decision.interval_steps)
    assert min_green >= 2 * interval, (
        f"min green {min_green}s is under two decision intervals ({2 * interval}s)"
    )
    # The baked static baseline must remain legal under the interlock.
    assert min_green <= 30.0, "static baseline serves 30s phases"
