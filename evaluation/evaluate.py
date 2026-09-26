import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agent.dqn_agent import DQNAgent
from agent.tabular_agent import TabularAgent
from common.config import load_cfg
from common.run import new_run
from common.tripinfo import aggregate, parse_tripinfo
from env.traci_env import TraciEnv

STATIC = "static"
TABULAR = "tabular"
DQN = "dqn"
AGENT_TYPES = [STATIC, TABULAR, DQN]

SUMMARY_FIELDS = [
    "agent_type",
    "demand_profile",
    "seed",
    "n_trips",
    "mean_waiting_time",
    "mean_time_loss",
    "mean_duration",
    "total_waiting_time",
]


def make_agent(agent_type, run_dir):
    if agent_type == TABULAR:
        agent = TabularAgent(load_cfg("tabular.yaml"))
    elif agent_type == DQN:
        agent = DQNAgent(load_cfg("dqn.yaml"))
    else:
        return None
    model_path = run_dir / "model" / ("agent.pkl" if agent_type == TABULAR else "agent.pt")
    agent.load(model_path)
    return agent


def run_eval(env, agent_type, seeds, profiles, run_dir):
    rows = []
    for profile in profiles:
        for seed in seeds:
            tripinfo = run_dir / f"tripinfo_{agent_type}_{profile}_seed{seed}.xml"
            if agent_type == STATIC:
                env.reset(seed=seed, demand_profile=profile, tripinfo_path=tripinfo, passive=True)
                done = False
                while not done:
                    _, _, done, _ = env.step(0)
            else:
                agent = make_agent(agent_type, run_dir)
                state = env.reset(seed=seed, demand_profile=profile, tripinfo_path=tripinfo, passive=False)
                done = False
                while not done:
                    action = agent.select_action(state, eps=0.0)
                    state, _, done, _ = env.step(action)
            env.close()
            trips = parse_tripinfo(tripinfo)
            agg = aggregate(trips)
            row = {
                "agent_type": agent_type,
                "demand_profile": profile,
                "seed": seed,
                **agg,
            }
            rows.append(row)
            print(f"{agent_type} {profile} seed={seed}: mean_wait={agg['mean_waiting_time']:.2f}")
    write_summary(rows, run_dir / "summary.csv")


def write_summary(rows, path):
    with open(path, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=SUMMARY_FIELDS)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in SUMMARY_FIELDS})


def main():
    parser = argparse.ArgumentParser(description="Three-way evaluation per architecture §6.")
    parser.add_argument("--static-dir", type=str, required=True, help="runs/static/<ts> dir")
    parser.add_argument("--tabular-dir", type=str, required=True, help="runs/tabular/<ts> dir")
    parser.add_argument("--dqn-dir", type=str, required=True, help="runs/dqn/<ts> dir")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--profiles", type=str, nargs="+", default=["light", "heavy", "surge"])
    args = parser.parse_args()
    sumo_cfg = load_cfg("sumo.yaml")
    reward_cfg = load_cfg("reward.yaml")
    env = TraciEnv(sumo_cfg, reward_cfg)
    run_dir = new_run("evaluation")
    for agent_type in AGENT_TYPES:
        if agent_type == STATIC:
            src = Path(args.static_dir)
            match = [p for p in src.rglob("summary.csv")]
            print(f"static summary from {match[0] if match else src}")
        else:
            src = Path(args.static_dir if agent_type == STATIC else (args.tabular_dir if agent_type == TABULAR else args.dqn_dir))
            run_eval(env, agent_type, args.seeds, args.profiles, run_dir)
    env.close()
    print(f"evaluation written to {run_dir}")


if __name__ == "__main__":
    main()