import os
from pathlib import Path

import numpy as np

from common.config import Cfg, PROJECT_ROOT, dump_yaml
from common.traci_access import get_traci
from digital_twin.state_builder import StateBuilder
from reward.reward_fn import RewardFn


class TraciEnv:
    def __init__(self, sumo_cfg: Cfg, reward_cfg: Cfg):
        self.scfg = sumo_cfg
        self.sb = StateBuilder(sumo_cfg)
        self.rf = RewardFn(reward_cfg)
        self.decision_interval = int(sumo_cfg.decision.interval_steps)
        self.step_length = float(sumo_cfg.sim.step_length_seconds)
        self.sim_end = float(sumo_cfg.sim.duration_seconds)
        self.tls_id = sumo_cfg.traffic_light.tls_id
        self.green_states = list(sumo_cfg.traffic_light.green_phase_states)
        self._traci = None
        self._started = False
        self._passive = False
        self.logical_phase = 0
        self._elapsed_phase = 0.0
        self._sim_time = 0.0
        self._episode_steps = 0
        self._snap = None

    def _t(self):
        if self._traci is None:
            self._traci = get_traci(self.scfg.paths.sumo_tools)
        return self._traci

    def _start_sumo(self, seed, profile, tripinfo_path):
        t = self._t()
        sumo_exe = os.path.join(
            str(self.scfg.paths.sumo_bin), "sumo.exe" if os.name == "nt" else "sumo"
        )
        args = [
            sumo_exe,
            "-n",
            str(PROJECT_ROOT / self.scfg.paths.network_file),
            "-r",
            str(PROJECT_ROOT / self.scfg.paths.route_template.format(profile=profile)),
            "--start",
            "--quit-on-end",
            "--seed",
            str(seed),
            # Keep SUMO's horizon identical to the agent's episode length.
            # Without this SUMO runs until the network drains, while the
            # episode terminates at sim.duration_seconds, so the two clocks
            # disagree about when the run ended.
            "-e",
            str(self.scfg.sim.duration_seconds),
            "--no-step-log",
            "--ignore-route-errors",
        ]
        if tripinfo_path:
            args += ["--tripinfo-output", str(tripinfo_path)]
        t.start(args, label=f"swarm_{seed}_{profile}")
        self._started = True
        self._sim_time = 0.0
        self._episode_steps = 0
        self.logical_phase = 0
        self._elapsed_phase = 0.0

    def _set_light(self, state):
        t = self._t()
        t.trafficlight.setRedYellowGreenState(self.tls_id, state)
        try:
            t.trafficlight.setPhaseDuration(self.tls_id, 1e5)
        except Exception:
            pass

    def reset(self, seed=0, demand_profile="light", tripinfo_path=None, passive=False):
        if self._started:
            try:
                self._t().close()
            except Exception:
                pass
            self._started = False
        self._passive = bool(passive)
        self._start_sumo(seed, demand_profile, tripinfo_path)
        if not self._passive:
            self._set_light(self.green_states[0])
        self.rf.reset()
        self.sb.reset()
        self._elapsed_phase = 0.0
        self._snap = self.sb.snapshot(self.logical_phase, self._elapsed_phase)
        return self.sb.build_state(self._snap)

    def _advance(self):
        t = self._t()
        for _ in range(self.decision_interval):
            t.simulationStep()
        interval_sec = self.decision_interval * self.step_length
        self._sim_time += interval_sec
        self._elapsed_phase += interval_sec

    def step(self, action):
        if not self._passive:
            if action == 1:
                self.logical_phase = 1 - self.logical_phase
                self._elapsed_phase = 0.0
                self._set_light(self.green_states[self.logical_phase])
        self._advance()
        self._episode_steps += 1
        snap = self.sb.snapshot(self.logical_phase, self._elapsed_phase)
        reward = self.rf.compute(snap)
        done = self._sim_time >= self.sim_end
        info = {
            "episode_step": self._episode_steps,
            "sim_time": self._sim_time,
            "phase": self.logical_phase,
            "wait_time": snap.cumulative_waiting_time,
            "queue_length": float(sum(snap.queues)),
            "total_stopped": snap.total_stopped,
        }
        self._snap = snap
        return self.sb.build_state(snap), reward, done, info

    def close(self):
        if self._started:
            try:
                self._t().close()
            except Exception:
                pass
            self._started = False