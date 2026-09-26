"""Consistency checks between the generated network and configs/sumo.yaml.

These guard a coupling that was silently wrong before the network was ever
generated. ``configs/sumo.yaml`` supplies the green phase state strings that
``TraciEnv`` hands to ``setRedYellowGreenState``, and those strings are
positional: character *i* controls signal *i*. The grouping netconvert picks
is therefore load-bearing, and getting it wrong would drive the wrong lanes
while still running without error.

netconvert emits one signal position per (approach lane x turn movement), so
4 approach edges with numLanes=2 produce 16 positions, not 8. The original
8-character state strings in sumo.yaml were an unvalidated guess and have
been corrected. These tests fail loudly if that ever drifts again.
"""

import os
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

from common.config import PROJECT_ROOT, load_cfg

NETWORK = PROJECT_ROOT / "sumo" / "network.net.xml"

pytestmark = pytest.mark.skipif(
    not NETWORK.exists(),
    reason="sumo/network.net.xml not generated yet (run netconvert, see sumo/README.md)",
)


@pytest.fixture(scope="module")
def net_root():
    return ET.parse(NETWORK).getroot()


@pytest.fixture(scope="module")
def link_to_edge(net_root):
    """Map each traffic-light link index to the approach edge it belongs to."""
    mapping = {}
    for conn in net_root.findall("connection"):
        if conn.get("tl") and conn.get("linkIndex") is not None:
            mapping[int(conn.get("linkIndex"))] = conn.get("from")
    return mapping


def test_single_traffic_light_at_expected_junction(net_root):
    tls = net_root.findall("tlLogic")
    assert len(tls) == 1, f"expected exactly 1 tlLogic, found {len(tls)}"
    assert tls[0].get("id") == load_cfg("sumo.yaml").traffic_light.tls_id


def test_traffic_light_has_sixteen_signal_positions(link_to_edge):
    """4 approach edges x 2 lanes x turn movements => 16 positions."""
    assert len(link_to_edge) == 16, (
        f"expected 16 signal positions, found {len(link_to_edge)}: {sorted(link_to_edge)}"
    )
    assert sorted(link_to_edge) == list(range(16))


def test_signal_positions_are_grouped_by_approach_edge(link_to_edge):
    """Positions must group by edge so a 16-char state string is meaningful."""
    expected = {
        **{i: "N_in" for i in range(0, 4)},
        **{i: "E_in" for i in range(4, 8)},
        **{i: "S_in" for i in range(8, 12)},
        **{i: "W_in" for i in range(12, 16)},
    }
    assert link_to_edge == expected, (
        "netconvert reordered the traffic light links; the 16-character state "
        f"strings in sumo.yaml are now wrong. Got {link_to_edge}, expected {expected}"
    )


def test_configured_phase_states_match_signal_count():
    scfg = load_cfg("sumo.yaml")
    states = list(scfg.traffic_light.green_phase_states)
    assert len(states) == 2, "architecture.md section 5.2 freezes a 2-phase action space"
    for state in states:
        assert len(state) == 16, (
            f"phase state {state!r} has {len(state)} positions but the traffic "
            "light has 16; TraCI would reject or misapply it"
        )
        assert set(state) <= {"g", "G", "r", "y", "o", "u", "s"}, f"bad signal chars in {state!r}"


def test_phase_states_are_complementary_and_axis_aligned():
    """Index 0 is north-south green, index 1 is east-west green."""
    ns_green, ew_green = list(load_cfg("sumo.yaml").traffic_light.green_phase_states)

    # North-south positions: 0-3 (N_in) and 8-11 (S_in)
    ns_positions = list(range(0, 4)) + list(range(8, 12))
    # East-west positions: 4-7 (E_in) and 12-15 (W_in)
    ew_positions = list(range(4, 8)) + list(range(12, 16))

    for i in ns_positions:
        assert ns_green[i] in ("g", "G"), f"position {i} should be green in the NS phase"
        assert ew_green[i] in ("r", "y"), f"position {i} should not be green in the EW phase"
    for i in ew_positions:
        assert ew_green[i] in ("g", "G"), f"position {i} should be green in the EW phase"
        assert ns_green[i] in ("r", "y"), f"position {i} should not be green in the NS phase"


def test_baked_in_baseline_program_is_60s_50_50(net_root):
    """architecture.md section 3.6: 60s cycle, 50/50 split, 30s per phase."""
    tls = net_root.findall("tlLogic")[0]
    phases = tls.findall("phase")
    assert len(phases) == 2, f"baseline must have exactly 2 phases, found {len(phases)}"

    durations = [float(p.get("duration")) for p in phases]
    assert durations == [30.0, 30.0], f"expected 30s/30s, got {durations}"
    assert sum(durations) == 60.0, "cycle must be 60 seconds"

    configured = list(load_cfg("sumo.yaml").traffic_light.green_phase_states)
    baked = [p.get("state") for p in phases]
    assert baked == configured, (
        f"baseline program {baked} does not match the states the agent can "
        f"apply {configured}; the static baseline and the learned agents would "
        "not face the same signal semantics, invalidating the comparison"
    )


@pytest.mark.real_traci
def test_environment_can_construct_a_real_state():
    """End-to-end against a live SUMO process over TraCI.

    Every other test in this suite runs against tests/fake_traci.py, so this is
    the only test that proves the real network, route file, traffic light id
    and phase state strings actually work together. The ``real_traci`` marker
    is required: without it the autouse conftest fixture would quietly supply
    the fake and this would pass without testing anything.
    """
    scfg = load_cfg("sumo.yaml")
    if not os.path.isdir(str(scfg.paths.sumo_bin)):
        pytest.skip(f"SUMO binaries not found at {scfg.paths.sumo_bin}")

    from env.traci_env import TraciEnv

    env = TraciEnv(scfg, load_cfg("reward.yaml"))
    try:
        state = env.reset(seed=1, demand_profile="light")
        assert state.shape == (7,)

        rewards = []
        for action in (0, 1, 1, 0, 0, 1):
            state, reward, done, info = env.step(action)
            assert state.shape == (7,)
            assert np_all_finite(state), "state contains non-finite values"
            assert reward <= 1e-9, f"reward must be a non-positive cost, got {reward}"
            rewards.append(reward)
            if done:
                break
        assert len(rewards) == 6
    finally:
        env.close()


def np_all_finite(arr):
    import numpy as np

    return bool(np.all(np.isfinite(arr)))
