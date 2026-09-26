from common.config import Cfg
from digital_twin.state_builder import StateSnapshot


class RewardFn:
    def __init__(self, reward_cfg: Cfg):
        self.lambda_queue = float(reward_cfg.get("lambda_queue", 0.25))
        self._prev_cwt = None

    def reset(self):
        self._prev_cwt = None

    def compute(self, snap: StateSnapshot) -> float:
        cwt = snap.cumulative_waiting_time
        delta = 0.0 if self._prev_cwt is None else cwt - self._prev_cwt
        self._prev_cwt = cwt
        queue_sum = float(sum(snap.queues))
        return -(delta) - self.lambda_queue * queue_sum