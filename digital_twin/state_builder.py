import numpy as np

from common.config import Cfg
from common.traci_access import get_traci


class StateSnapshot:
    __slots__ = (
        "queues",
        "phase_idx",
        "elapsed_phase",
        "cumulative_waiting_time",
        "total_stopped",
    )

    def __init__(self, queues, phase_idx, elapsed_phase, cumulative_waiting_time, total_stopped):
        self.queues = list(queues)
        self.phase_idx = int(phase_idx)
        self.elapsed_phase = float(elapsed_phase)
        self.cumulative_waiting_time = float(cumulative_waiting_time)
        self.total_stopped = int(total_stopped)


class StateBuilder:
    def __init__(self, sumo_cfg: Cfg):
        self.cfg = sumo_cfg
        self.approach_edges = list(sumo_cfg.state.approach_edges)
        self.num_phases = int(sumo_cfg.state.num_phases)
        self.queue_norm = float(sumo_cfg.state.queue_normalization)
        self.elapsed_norm = float(sumo_cfg.state.elapsed_normalization)
        self._traci = None
        self._edge_prev = {e: 0.0 for e in self.approach_edges}
        self._cum_wait = 0.0

    def reset(self):
        """Zero the waiting-time accumulator at the start of an episode."""
        self._edge_prev = {e: 0.0 for e in self.approach_edges}
        self._cum_wait = 0.0

    def _t(self):
        if self._traci is None:
            self._traci = get_traci(self.cfg.paths.sumo_tools)
        return self._traci

    def snapshot(self, phase_idx, elapsed_phase) -> StateSnapshot:
        t = self._t()
        queues = []
        total_stopped = 0
        per_edge_wait = []
        for edge_id in self.approach_edges:
            halted = float(t.edge.getLastStepHaltingNumber(edge_id))
            queues.append(halted)
            total_stopped += int(halted)
            per_edge_wait.append(float(t.edge.getWaitingTime(edge_id)))

        # edge.getWaitingTime() is NOT cumulative: it is the waiting time
        # summed over the vehicles currently on that edge, so it DROPS
        # whenever a queue discharges. Differencing it directly (the previous
        # implementation) handed the agent large spurious positive rewards for
        # vehicles leaving the network, which is not a function of the signal
        # decision and invites a pathological oscillating policy.
        #
        # Accumulating only positive per-edge increases is exact: waiting
        # accrued while vehicles sit on an edge is added incrementally, and by
        # the time they leave, that waiting has already been counted, so the
        # drop must not be subtracted. The result is monotonically
        # non-decreasing, which is what "cumulative waiting time" in
        # architecture.md section 5.4 requires.
        for edge_id, current in zip(self.approach_edges, per_edge_wait):
            previous = self._edge_prev[edge_id]
            if current > previous:
                self._cum_wait += current - previous
            self._edge_prev[edge_id] = current

        return StateSnapshot(
            queues=queues,
            phase_idx=phase_idx,
            elapsed_phase=elapsed_phase,
            cumulative_waiting_time=self._cum_wait,
            total_stopped=total_stopped,
        )

    def build_state(self, snap: StateSnapshot) -> np.ndarray:
        q = np.clip(np.asarray(snap.queues, dtype=np.float32) / self.queue_norm, 0.0, 1.0)
        phase = float(snap.phase_idx) / max(self.num_phases - 1, 1)
        elapsed = np.clip(np.float32(snap.elapsed_phase) / self.elapsed_norm, 0.0, 1.0)
        emergency = 1.0 if self.cfg.state.emergency_flag_on else 0.0
        return np.concatenate([q, [phase, elapsed, emergency]]).astype(np.float32)