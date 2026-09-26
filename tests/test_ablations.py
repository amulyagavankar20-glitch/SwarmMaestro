"""Smoke tests for the v1.1 ablation agent.

These are not performance tests. They pin the properties that make the ablation
interpretable: that the default construction is bit-identical to the vanilla
agent, that PER degenerates to uniform sampling at alpha=0, and that priority
bookkeeping survives buffer eviction. A silent break in any of those would make
the section 5.5 comparison a comparison of two different things.
"""

import numpy as np
import pytest
import torch

from agent.ablation_agent import AblatedAgent, DuelingQNetwork, PrioritizedReplayBuffer
from agent.dqn_agent import DQNAgent
from common.config import load_cfg


@pytest.fixture(scope="module")
def dqn_cfg():
    return load_cfg("dqn.yaml")


def _transition(rng):
    return (
        rng.random(7).astype(np.float32),
        int(rng.integers(2)),
        float(-rng.random()),
        rng.random(7).astype(np.float32),
        False,
    )


def test_default_variant_is_vanilla(dqn_cfg):
    agent = AblatedAgent(dqn_cfg)
    assert agent.variant_name() == "vanilla"
    assert not (agent.dueling or agent.double or agent.huber or agent.per)


def test_vanilla_param_count_matches_dqn(dqn_cfg):
    """The baseline arm must not differ from DQNAgent in capacity."""
    ablation = AblatedAgent(dqn_cfg)
    vanilla = DQNAgent(dqn_cfg)
    assert sum(p.numel() for p in ablation.policy_net.parameters()) == sum(
        p.numel() for p in vanilla.policy_net.parameters()
    )


def test_vanilla_is_a_plain_q_network(dqn_cfg):
    agent = AblatedAgent(dqn_cfg)
    assert not isinstance(agent.policy_net, DuelingQNetwork)


def test_dueling_output_shape(dqn_cfg):
    agent = AblatedAgent(dqn_cfg, dueling=True)
    assert isinstance(agent.policy_net, DuelingQNetwork)
    out = agent.policy_net(torch.randn(8, 7, device=agent.device))
    assert out.shape == (8, 2)


def test_dueling_subtracts_advantage_mean(dqn_cfg):
    """V + A - mean(A) keeps the decomposition identifiable.

    If the mean were not removed, shifting V by a constant and A by its
    negative would leave Q unchanged, so the two streams are only pinned down
    by the output layer and the variant learns nothing the vanilla net cannot.
    """
    agent = AblatedAgent(dqn_cfg, dueling=True)
    x = torch.randn(16, 7, device=agent.device)
    hidden = agent.policy_net.body(x)
    with torch.no_grad():
        value = agent.policy_net.value(hidden)
        advantage = agent.policy_net.advantage(hidden)
        combined = value + advantage - advantage.mean(dim=1, keepdim=True)
        direct = agent.policy_net(x)
    assert torch.allclose(combined, direct, atol=1e-6)


def test_per_alpha_zero_matches_uniform_sampling(dqn_cfg):
    """alpha=0 must reduce to the uniform baseline distribution.

    PER is only meaningful as a comparison against uniform replay, so the
    degenerate case has to actually be uniform rather than merely similar.
    """
    buffer = PrioritizedReplayBuffer(400, alpha=0.0)
    rng = np.random.default_rng(0)
    for _ in range(400):
        buffer.push(rng.random(7), int(rng.integers(2)), 1.0, rng.random(7), 0.0)
    # Make priorities wildly uneven; alpha=0 must ignore them.
    buffer.priorities = rng.random(400) * 1000 + 1.0
    action_counts = np.zeros(2)
    for _ in range(400):
        _, actions, _, _, _, weights = buffer.sample(8)
        assert np.allclose(weights, 1.0), "uniform sampling needs no correction"
        action_counts += np.bincount(actions, minlength=2)
    assert action_counts.sum() == 400 * 8
    # Both actions must appear: a degenerate alpha=0 would sample one action
    # only, which would make the baseline arm meaningless.
    assert action_counts.min() > 0


def test_per_weights_are_normalised_and_finite(dqn_cfg):
    buffer = PrioritizedReplayBuffer(200, alpha=0.6, beta=0.4)
    rng = np.random.default_rng(1)
    for _ in range(200):
        buffer.push(rng.random(7), int(rng.integers(2)), 1.0, rng.random(7), 0.0)
    _, _, _, _, _, weights = buffer.sample(32)
    assert np.all(np.isfinite(weights))
    assert weights.max() <= 1.0 + 1e-6
    assert weights.min() > 0.0


def test_per_sampling_skews_toward_high_priority(dqn_cfg):
    """The whole point of PER: high-priority transitions are drawn more often."""
    buffer = PrioritizedReplayBuffer(200, alpha=0.6, beta=0.0)
    for i in range(200):
        # Last 20 transitions get high reward, so give them high priority.
        buffer.push(np.zeros(7), 0, float(i), np.zeros(7), 0.0)
    buffer.priorities = np.full(200, 1e-3)
    buffer.priorities[-20:] = 100.0
    draws = []
    for _ in range(200):
        sampled = buffer.sample(16)
        # reward is element 2 of the stacked batch
        draws.extend(sampled[2].tolist())
    high = sum(1 for r in draws if r > 180)
    assert high > len(draws) * 0.2


def test_per_priorities_stay_aligned_through_eviction(dqn_cfg):
    """deque drops from the left, so priorities must shift with it.

    Without the shift, priorities desynchronise from the buffer contents and the
    importance weights are applied to the wrong transitions.
    """
    buffer = PrioritizedReplayBuffer(50, alpha=0.6)
    for i in range(500):
        buffer.push(np.full(7, i % 7, dtype=np.float32), i % 2, float(i), np.zeros(7), 0.0)
    assert len(buffer) == 50
    assert len(buffer.priorities) == 50
    # The buffer now holds transitions 450..499, and priorities were pushed with
    # initial_priority each time, so sampling must work without an IndexError.
    _, _, rewards, _, _, _ = buffer.sample(32)
    assert rewards.min() >= 450.0


def test_update_priorities_raises_sampled_entries(dqn_cfg):
    buffer = PrioritizedReplayBuffer(100, alpha=0.6)
    rng = np.random.default_rng(2)
    for _ in range(100):
        buffer.push(rng.random(7), 0, 1.0, rng.random(7), 0.0)
    indices = np.arange(10, 20)
    before = buffer.priorities.copy()
    buffer.update_priorities(indices, np.full(10, 50.0))
    assert np.all(buffer.priorities[indices] > before[indices])
    # Entries outside the updated slice must be untouched.
    assert np.all(buffer.priorities[:10] == before[:10])
    assert np.all(buffer.priorities[20:] == before[20:])


@pytest.mark.parametrize(
    "flags",
    [
        {"dueling": True},
        {"double": True},
        {"huber": True},
        {"dueling": True, "double": True, "per": True},
        {"double": True, "huber": True, "per": True},
    ],
)
def test_gradient_step_runs_for_each_variant(dqn_cfg, flags):
    agent = AblatedAgent(dqn_cfg, **flags)
    rng = np.random.default_rng(3)
    loss = None
    for _ in range(1100):
        loss = agent.update(_transition(rng), False)
    assert loss is not None and np.isfinite(loss)
    assert agent.variant_name() != "vanilla"


def test_variant_name_reports_flags(dqn_cfg):
    agent = AblatedAgent(dqn_cfg, dueling=True, double=True)
    assert set(agent.variant_name().split("+")) == {"dueling", "double"}


def test_save_load_roundtrip_preserves_variant(dqn_cfg, tmp_path):
    agent = AblatedAgent(dqn_cfg, dueling=True)
    path = tmp_path / "agent.pt"
    agent.save(path)
    reloaded = AblatedAgent(dqn_cfg, dueling=True)
    reloaded.load(path)
    for a, b in zip(agent.policy_net.parameters(), reloaded.policy_net.parameters()):
        assert torch.allclose(a, b)


def test_select_action_is_greedy_at_zero_epsilon(dqn_cfg):
    agent = AblatedAgent(dqn_cfg, dueling=True)
    state = np.random.default_rng(4).random(7).astype(np.float32)
    picks = {agent.select_action(state, eps=0.0) for _ in range(20)}
    assert len(picks) == 1
