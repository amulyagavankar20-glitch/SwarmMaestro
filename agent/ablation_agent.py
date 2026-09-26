"""v1.1 architecture ablations, per architecture.md section 5.5.

Three variants, each a drop-in for the vanilla DQN and each ablated against it
under the section 6 protocol (greedy only, held-out profiles, >=3 training runs):

- Dueling:  Q = V(s) + A(s,a) - mean_a A(s,a). Separates "how good is this
  state" from "how good is this action relative to the alternatives", which is
  the natural factorisation for a keep/switch pair where the value of the state
  often dominates the choice between two structurally similar actions.
- Double:   selects with the online net, evaluates with the target net. The
  vanilla target's argmax is evaluated by the same net that produced it, so the
  max is biased upward and the regression target is systematically inflated.
  With only two actions the bias is small but the reward is large and negative
  in magnitude (see section 5.5), so the error is not negligible.
- Huber:    reported alongside the above because the three are only comparable
  against a matched loss. Comparing a Huber-trained variant to an MSE-trained
  baseline would confound the architecture change with the loss change, so the
  MSE numbers stay the headline and Huber is a separate arm.

Nothing here changes the 7-D state or the {keep, switch} action space; those are
frozen interfaces (sections 5.1, 5.2) and an architecture ablation must not move
them, or the comparison stops being an ablation.
"""

import copy

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from agent.agent_abc import BaseAgent
from agent.dqn_agent import QNetwork
from agent.replay_buffer import ReplayBuffer
from common.config import Cfg


class DuelingQNetwork(nn.Module):
    """Value stream and advantage stream recombined into Q values.

    The mean is subtracted from the advantage stream so the decomposition is
    identifiable -- without it, V and A can drift apart by a constant and the
    net is only pinned down by the final linear layer.
    """

    def __init__(self, state_dim, hidden_dims, num_actions):
        super().__init__()
        self.num_actions = num_actions
        layers = []
        prev = state_dim
        for hidden in hidden_dims:
            layers.append(nn.Linear(prev, hidden))
            layers.append(nn.ReLU())
            prev = hidden
        self.body = nn.Sequential(*layers)
        self.value = nn.Linear(prev, 1)
        self.advantage = nn.Linear(prev, num_actions)

    def forward(self, x):
        hidden = self.body(x)
        value = self.value(hidden)
        advantage = self.advantage(hidden)
        return value + advantage - advantage.mean(dim=1, keepdim=True)


class PrioritizedReplayBuffer(ReplayBuffer):
    """Proportional prioritized experience replay, with importance weights.

    Priorities are the TD error magnitude from the most recent gradient step for
    that transition, which is only available once a transition has been sampled
    at least once -- so `push` seeds new transitions with `initial_priority`
    rather than silently dropping them from consideration. A dropped transition
    is never learned from again, which would quietly make this buffer a smaller
    and differently-distributed dataset than the uniform one it is being
    compared against.

    Sampling is stochastic-proportional, so the weights are corrected by
    1/priority and normalised by their max. The alpha exponent and the
    epsilon both matter: alpha=0 degenerates to exactly uniform sampling, which
    is the case that must reproduce the vanilla baseline.
    """

    def __init__(self, size, alpha=0.6, beta=0.4, epsilon=1e-6, initial_priority=1.0):
        super().__init__(size)
        self.alpha = float(alpha)
        self.beta = float(beta)
        self.epsilon = float(epsilon)
        self.initial_priority = float(initial_priority)
        self.priorities = None

    def _rebuild(self):
        if self.priorities is None or len(self.priorities) != len(self.buffer):
            self.priorities = np.full(len(self.buffer), self.initial_priority, dtype=np.float64)

    def push(self, state, action, reward, next_state, done):
        super().push(state, action, reward, next_state, done)
        if self.priorities is None or len(self.priorities) < len(self.buffer):
            self._rebuild()
        else:
            # deque evicted the oldest entry; shift priorities to stay aligned.
            self.priorities = np.append(self.priorities[1:], self.initial_priority)

    def sample(self, batch_size):
        """Always returns 6 values, so arity never depends on alpha.

        Falling back to the parent's 5-tuple at alpha=0 made the return shape a
        function of configuration rather than of buffer type, and callers
        unpacking importance weights then failed at the exact setting that is
        supposed to reproduce the uniform baseline.
        """
        self._rebuild()
        if self.alpha == 0.0:
            states, actions, rewards, next_states, dones = super().sample(batch_size)
            # Uniform sampling needs no correction: every weight is equal, so
            # the normalised vector is all ones.
            ones = np.ones(batch_size, dtype=np.float32)
            return states, actions, rewards, next_states, dones, ones
        scaled = np.power(self.priorities + self.epsilon, self.alpha)
        total = scaled.sum()
        if total <= 0:
            states, actions, rewards, next_states, dones = super().sample(batch_size)
            ones = np.ones(batch_size, dtype=np.float32)
            return states, actions, rewards, next_states, dones, ones
        probs = scaled / total
        indices = np.random.choice(len(self.buffer), size=batch_size, replace=False, p=probs)
        batch = [self.buffer[i] for i in indices]
        states = np.stack([t[0] for t in batch])
        actions = np.array([t[1] for t in batch], dtype=np.int64)
        rewards = np.array([t[2] for t in batch], dtype=np.float32)
        next_states = np.stack([t[3] for t in batch])
        dones = np.array([t[4] for t in batch], dtype=np.float32)

        # Importance-sampling weights, corrected and normalised.
        priorities = self.priorities[indices]
        weights = np.power(len(self.buffer) * priorities + self.epsilon, -self.beta)
        weights = weights / weights.max()
        return states, actions, rewards, next_states, dones, weights.astype(np.float32)

    def update_priorities(self, indices, td_errors):
        self.priorities[indices] = np.abs(td_errors) + self.epsilon




class AblatedAgent(BaseAgent):
    """Vanilla DQN with independently switchable v1.1 modifications.

    Defaults reproduce the vanilla agent exactly, which is what makes the
    ablation interpretable: one flag at a time against an unchanged baseline.
    """

    def __init__(self, dqn_cfg: Cfg, state_dim=7, num_actions=2, device=None,
                 dueling=False, double=False, huber=False, per=False,
                 per_alpha=0.6, per_beta=0.4):
        agent_cfg = dqn_cfg.agent
        self.gamma = float(agent_cfg.gamma)
        self.alpha = float(agent_cfg.alpha)
        self.batch_size = int(agent_cfg.batch_size)
        self.train_start_size = int(agent_cfg.train_start_size)
        self.target_sync_interval = int(agent_cfg.target_sync_interval)
        self.epsilon = float(agent_cfg.epsilon_start)
        self.epsilon_min = float(agent_cfg.epsilon_min)
        self.epsilon_decay_steps = int(agent_cfg.epsilon_decay_steps)
        self.num_actions = num_actions
        self.dueling = bool(dueling)
        self.double = bool(double)
        self.huber = bool(huber)
        self.per = bool(per)
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        net_cls = DuelingQNetwork if self.dueling else QNetwork
        self.policy_net = net_cls(state_dim, list(agent_cfg.hidden_dims), num_actions).to(self.device)
        self.state_dim = state_dim
        self.target_net = copy.deepcopy(self.policy_net)
        self.optimizer = torch.optim.Adam(self.policy_net.parameters(), lr=self.alpha)
        if self.per:
            self.replay_buffer = PrioritizedReplayBuffer(
                int(agent_cfg.buffer_size), alpha=per_alpha, beta=per_beta
            )
        else:
            self.replay_buffer = ReplayBuffer(int(agent_cfg.buffer_size))
        self._transitions_seen = 0
        self._gradient_steps = 0
        # PER needs the sampled indices to write TD errors back; sampling
        # uniformly-with-replacement keeps indices and buffer contents aligned
        # without the buffer having to expose its own selection order.
        self._per_indices = None

    def select_action(self, state, eps=None):
        epsilon = self.epsilon if eps is None else eps
        if np.random.random() < epsilon:
            return int(np.random.randint(self.num_actions))
        with torch.no_grad():
            tensor = torch.as_tensor(np.asarray(state, dtype=np.float32), device=self.device).unsqueeze(0)
            return int(self.policy_net(tensor).argmax(dim=1).item())

    def update(self, transition, done):
        self._transitions_seen += 1
        if transition is not None:
            state, action, reward, next_state, trans_done = transition
            self.replay_buffer.push(state, action, reward, next_state, trans_done)
            self._decay_epsilon()
        if self._transitions_seen >= self.train_start_size:
            return self._gradient_step()
        return None

    def _decay_epsilon(self):
        progress = self._transitions_seen / max(self.epsilon_decay_steps, 1)
        self.epsilon = max(self.epsilon_min, 1.0 - progress * (1.0 - self.epsilon_min))

    def _sample(self):
        """Returns (batch, importance_weights_tensor_or_None).

        The uniform buffer returns 5 values and PER returns 6, so the arity is
        resolved here rather than at the call site.
        """
        out = self.replay_buffer.sample(self.batch_size)
        if len(out) == 6:
            states, actions, rewards, next_states, dones, weights = out
            return (states, actions, rewards, next_states, dones), torch.as_tensor(
                weights, device=self.device
            ).unsqueeze(1)
        return out, None

    def _gradient_step(self):
        if len(self.replay_buffer) < self.batch_size:
            return None
        (states, actions, rewards, next_states, dones), weights = self._sample()
        states = torch.as_tensor(states, device=self.device)
        actions = torch.as_tensor(actions, device=self.device).unsqueeze(1)
        rewards = torch.as_tensor(rewards, device=self.device).unsqueeze(1)
        next_states = torch.as_tensor(next_states, device=self.device)
        dones = torch.as_tensor(dones, device=self.device).unsqueeze(1)

        with torch.no_grad():
            if self.double:
                # Online net picks the action, target net scores it. Vanilla uses
                # the target net for both, which biases the max upward.
                # gather() returns a plain tensor, not the namedtuple that
                # max() returns, so it must be indexed directly -- `.values`
                # here would be the builtin dict.values method.
                best = self.policy_net(next_states).argmax(dim=1, keepdim=True)
                next_q = self.target_net(next_states).gather(1, best)
            else:
                next_q = self.target_net(next_states).max(dim=1, keepdim=True).values
            targets = rewards + self.gamma * next_q * (1.0 - dones)

        pred = self.policy_net(states).gather(1, actions)
        td = pred - targets
        if self.huber:
            loss = F.smooth_l1_loss(pred, targets, reduction="none")
        else:
            loss = F.mse_loss(pred, targets, reduction="none")
        if weights is not None:
            loss = loss * weights
        loss = loss.mean()

        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        self._gradient_steps += 1
        if self._gradient_steps % self.target_sync_interval == 0:
            self.target_net.load_state_dict(self.policy_net.state_dict())
        return float(loss.item())

    def sync_target(self):
        self.target_net.load_state_dict(self.policy_net.state_dict())

    def mean_q_value(self):
        if len(self.replay_buffer) < self.batch_size:
            return 0.0
        states, _, _, _, _ = self.replay_buffer.sample(self.batch_size)[:5]
        with torch.no_grad():
            q = self.policy_net(torch.as_tensor(states, device=self.device))
        return float(q.max(dim=1).values.mean().item())

    def variant_name(self):
        parts = [p for p, on in
                 (("dueling", self.dueling), ("double", self.double),
                  ("huber", self.huber), ("per", self.per)) if on]
        return "+".join(parts) if parts else "vanilla"

    def save(self, path):
        torch.save(
            {
                "policy": self.policy_net.state_dict(),
                "target": self.target_net.state_dict(),
                "epsilon": self.epsilon,
                "steps": self._transitions_seen,
                "variant": self.variant_name(),
            },
            path,
        )

    def load(self, path):
        data = torch.load(path, map_location=self.device)
        self.policy_net.load_state_dict(data["policy"])
        self.target_net.load_state_dict(data["target"])
        self.epsilon = data.get("epsilon", 1.0)
        self._transitions_seen = data.get("steps", 0)
