import numpy as np

from common.config import load_cfg
from env.traci_env import TraciEnv


def make_env():
    sumo_cfg = load_cfg("sumo.yaml")
    reward_cfg = load_cfg("reward.yaml")
    return TraciEnv(sumo_cfg, reward_cfg)


def test_reset_returns_7dim_state():
    env = make_env()
    state = env.reset(seed=0, demand_profile="light")
    assert isinstance(state, np.ndarray)
    assert state.shape == (7,)
    assert env._started is True
    env.close()


def test_step_shapes_and_info():
    env = make_env()
    env.reset(seed=0, demand_profile="light")
    next_state, reward, done, info = env.step(0)
    assert next_state.shape == (7,)
    assert isinstance(reward, float)
    assert isinstance(done, bool)
    assert set(
        ["episode_step", "sim_time", "phase", "wait_time", "queue_length", "total_stopped"]
    ) <= set(info.keys())
    env.close()


def test_preset_light_set_on_reset():
    env = make_env()
    env.reset(seed=1, demand_profile="light")
    assert env._traci.trafficlight.set_state is not None
    assert env._traci.trafficlight.set_state[1] == env.green_states[0]
    env.close()


def test_switch_action_toggles_green_state():
    """A switch toggles the light, once the minimum green has elapsed.

    The first decision cannot switch: the phase has just started, so the
    minimum-green interlock refuses it. See tests/test_min_green.py for the
    interlock itself.
    """
    env = make_env()
    min_green = float(env.scfg.traffic_light.min_green_seconds)
    interval = env.decision_interval * env.step_length
    env.reset(seed=2, demand_profile="light")

    for _ in range(int(min_green / interval) + 1):
        _, _, _, info = env.step(1)
        if not info["switch_blocked"]:
            break

    assert env._traci.trafficlight.set_state[1] == env.green_states[1]
    assert env.logical_phase == 1
    env.close()


def test_keep_action_does_not_toggle():
    env = make_env()
    env.reset(seed=3, demand_profile="light")
    env.step(0)
    assert env.logical_phase == 0
    env.close()


def test_episode_terminates_at_sim_end():
    env = make_env()
    env.reset(seed=4, demand_profile="light")
    done = False
    steps = 0
    while not done:
        _, _, done, _ = env.step(0)
        steps += 1
        assert steps < 1_000_000
    assert steps == int(env.sim_end // (env.decision_interval * env.step_length))
    env.close()


def test_passive_mode_no_light_override():
    env = make_env()
    env.reset(seed=5, demand_profile="light", passive=True)
    assert env._traci.trafficlight.set_state is None
    env.close()


def test_cumulative_wait_grows():
    env = make_env()
    env.reset(seed=6, demand_profile="light")
    state, reward, done, info = env.step(0)
    wait_1 = info["wait_time"]
    state, reward, done, info = env.step(0)
    wait_2 = info["wait_time"]
    assert wait_2 > wait_1