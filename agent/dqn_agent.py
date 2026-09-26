import copy

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from agent.agent_abc import BaseAgent
from agent.replay_buffer import ReplayBuffer
from common.config import Cfg


class QNetwork(nn.Module):
    def __init__(self, state_dim, hidden_dims, num_actions):
        super().__init__()
        layers = []
        prev = state_dim
        for hidden in hidden_dims:
            layers.append(nn.Linear(prev, hidden))
            layers.append(nn.ReLU())
            prev = hidden
        layers.append(nn.Linear(prev, num_actions))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class DQNAgent(BaseAgent):
    def __init__(self, dqn_cfg: Cfg, state_dim=7, num_actions=2, device=None):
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
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.policy_net = QNetwork(state_dim, list(agent_cfg.hidden_dims), num_actions).to(self.device)
        self.target_net = copy.deepcopy(self.policy_net)
        self.optimizer = torch.optim.Adam(self.policy_net.parameters(), lr=self.alpha)
        self.replay_buffer = ReplayBuffer(int(agent_cfg.buffer_size))
        self._transitions_seen = 0
        self._gradient_steps = 0

    def select_action(self, state, eps=None):
        epsilon = self.epsilon if eps is None else eps
        if np.random.random() < epsilon:
            return int(np.random.randint(self.num_actions))
        with torch.no_grad():
            tensor = torch.as_tensor(np.asarray(state, dtype=np.float32), device=self.device).unsqueeze(0)
            q_values = self.policy_net(tensor)
            return int(q_values.argmax(dim=1).item())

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

    def _gradient_step(self):
        if len(self.replay_buffer) < self.batch_size:
            return None
        states, actions, rewards, next_states, dones = self.replay_buffer.sample(self.batch_size)
        states = torch.as_tensor(states, device=self.device)
        actions = torch.as_tensor(actions, device=self.device).unsqueeze(1)
        rewards = torch.as_tensor(rewards, device=self.device).unsqueeze(1)
        next_states = torch.as_tensor(next_states, device=self.device)
        dones = torch.as_tensor(dones, device=self.device).unsqueeze(1)
        with torch.no_grad():
            next_q = self.target_net(next_states).max(dim=1, keepdim=True).values
            targets = rewards + self.gamma * next_q * (1.0 - dones)
        pred = self.policy_net(states).gather(1, actions)
        loss = F.mse_loss(pred, targets)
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
        """Mean max-Q over a batch of buffered states.

        architecture.md section 7 names Q-values as one of the three training
        signals to track, alongside loss and epsilon.
        """
        if len(self.replay_buffer) < self.batch_size:
            return 0.0
        states, _, _, _, _ = self.replay_buffer.sample(self.batch_size)
        with torch.no_grad():
            q = self.policy_net(torch.as_tensor(states, device=self.device))
        return float(q.max(dim=1).values.mean().item())

    def save(self, path):
        torch.save(
            {
                "policy": self.policy_net.state_dict(),
                "target": self.target_net.state_dict(),
                "epsilon": self.epsilon,
                "steps": self._transitions_seen,
            },
            path,
        )

    def load(self, path):
        data = torch.load(path, map_location=self.device)
        self.policy_net.load_state_dict(data["policy"])
        self.target_net.load_state_dict(data["target"])
        self.epsilon = data.get("epsilon", 1.0)
        self._transitions_seen = data.get("steps", 0)