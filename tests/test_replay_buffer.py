import pytest

from agent.replay_buffer import ReplayBuffer


def sample_transition(bound=0.5):
    return (
        [float(bound), 0.1, 0.2, 0.3, 0.5, 0.7, 0.0],
        1 if bound > 0.5 else 0,
        -0.5,
        [float(bound), 0.4, 0.2, 0.1, 0.0, 0.5, 0.0],
        0.0,
    )


def test_single_push():
    buf = ReplayBuffer(10)
    t = sample_transition()
    buf.push(*t)
    assert len(buf) == 1


def test_sample_sizes():
    buf = ReplayBuffer(100)
    for i in range(10):
        buf.push(*sample_transition(i / 10))
    states, actions, rewards, next_states, dones = buf.sample(4)
    assert states.shape == (4, 7)
    assert actions.shape == (4,)
    assert rewards.shape == (4,)
    assert next_states.shape == (4, 7)
    assert dones.shape == (4,)


def test_capacity_bound():
    buf = ReplayBuffer(5)
    for i in range(20):
        buf.push(*sample_transition(i / 20))
    assert len(buf) == 5


def test_sample_more_than_capacity_fails():
    buf = ReplayBuffer(3)
    for i in range(3):
        buf.push(*sample_transition(i / 3))
    with pytest.raises(ValueError):
        buf.sample(5)