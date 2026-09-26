import pickle

import numpy as np

from agent.agent_abc import BaseAgent
from common.config import Cfg


class TabularAgent(BaseAgent):
    def __init__(self, tabular_cfg: Cfg, num_actions=2):
        agent_cfg = tabular_cfg.agent
        state_cfg = tabular_cfg.state
        self.alpha = float(agent_cfg.alpha)
        self.gamma = float(agent_cfg.gamma)
        self.epsilon = float(agent_cfg.epsilon_start)
        self.epsilon_min = float(agent_cfg.epsilon_min)
        self.epsilon_decay = float(agent_cfg.epsilon_decay)
        self.queue_buckets = np.asarray(state_cfg.queue_buckets, dtype=np.float64)
        self.elapsed_buckets = np.asarray(state_cfg.elapsed_buckets, dtype=np.float64)
        self.num_actions = num_actions
        self.q_table = {}

    def discretize(self, state):
        state = np.asarray(state, dtype=np.float64)
        queue_bins = tuple(int(np.digitize(x, self.queue_buckets)) for x in state[:4])
        phase = int(round(float(state[4])))
        elapsed = int(np.digitize(float(state[5]), self.elapsed_buckets))
        return (queue_bins[0], queue_bins[1], queue_bins[2], queue_bins[3], phase, elapsed)

    def select_action(self, state, eps=None):
        epsilon = self.epsilon if eps is None else eps
        key = self.discretize(state)
        if np.random.random() < epsilon:
            return int(np.random.randint(self.num_actions))
        row = self.q_table.get(key)
        if row is None:
            return int(np.random.randint(self.num_actions))
        return int(np.argmax(row))

    def update(self, transition, done):
        state, action, reward, next_state, _ = transition
        key = self.discretize(state)
        next_key = self.discretize(next_state)
        row = self.q_table.setdefault(key, [0.0] * self.num_actions)
        next_row = self.q_table.get(next_key)
        next_max = 0.0 if done else (max(next_row) if next_row else 0.0)
        target = reward + self.gamma * next_max
        row[action] += self.alpha * (target - row[action])
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

    def save(self, path):
        with open(path, "wb") as fh:
            pickle.dump({"q_table": self.q_table, "epsilon": self.epsilon}, fh)

    def load(self, path):
        with open(path, "rb") as fh:
            data = pickle.load(fh)
        self.q_table = data["q_table"]
        self.epsilon = data["epsilon"]