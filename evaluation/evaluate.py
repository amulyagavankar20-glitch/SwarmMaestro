"""Three-way evaluation per architecture.md section 6.

Every arm of the comparison -- static fixed-time, tabular Q-learning and DQN
-- is executed here, in this process, over the identical seed x demand-profile
matrix. That is deliberate: architecture.md section 3.6 states that a baseline
which is not tested under identical conditions is not a fair comparison, and
merging summaries produced by separate runs is exactly how that guarantee gets
lost. Greedy policies only (eps = 0), and metrics come solely from parsed
tripinfo.xml, never from training logs.
"""

import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agent.dqn_agent import DQNAgent
from agent.tabular_agent import TabularAgent
from common.config import dump_yaml, load_cfg
from common.run import MetricsWriter, new_run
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


def make_agent(agent_type, model_dir):
    """Load a trained agent from its own training run directory.

    The model must come from the training run, not the evaluation run: the
    evaluation directory has no model/ subdirectory.
    """
    if agent_type == TABULAR:
        agent = TabularAgent(load_cfg("tabular.yaml"))
        agent.load(Path(model_dir) / "model" / "agent.pkl")
    elif agent_type == DQN:
        agent = DQNAgent(load_cfg("dqn.yaml"))
        agent.load(Path(model_dir) / "model" / "agent.pt")
    else:
        return None
    return agent


def run_one(env, agent, agent_type, seed, profile, run_dir, metrics):
    """Run a single (agent, seed, profile) episode and return its summary row."""
    tripinfo = run_dir / f"tripinfo_{agent_type}_{profile}_seed{seed}.xml"

    if agent_type == STATIC:
        # Passive mode: SUMO runs the 30s/30s program baked into the network,
        # so the baseline is the program itself rather than Python emulation.
        env.reset(seed=seed, demand_profile=profile, tripinfo_path=tripinfo, passive=True)
        done = False
        while not done:
            _, reward, done, info = env.step(0)
            metrics.write(
                {
                    "episode": 0,
                    "step": info["episode_step"],
                    "wait_time": info["wait_time"],
                    "queue_length": info["queue_length"],
                    "reward": reward,
                    "seed": seed,
                    "demand_profile": profile,
                    "agent_type": agent_type,
                }
            )
    else:
        state = env.reset(
            seed=seed, demand_profile=profile, tripinfo_path=tripinfo, passive=False
        )
        done = False
        while not done:
            action = agent.select_action(state, eps=0.0)  # greedy only, never eps
            state, reward, done, info = env.step(action)
            metrics.write(
                {
                    "episode": 0,
                    "step": info["episode_step"],
                    "wait_time": info["wait_time"],
                    "queue_length": info["queue_length"],
                    "reward": reward,
                    "seed": seed,
                    "demand_profile": profile,
                    "agent_type": agent_type,
                }
            )

    env.close()

    trips = parse_tripinfo(tripinfo)
    agg = aggregate(trips)
    row = {"agent_type": agent_type, "demand_profile": profile, "seed": seed, **agg}
    print(
        f"  {agent_type:<8} {profile:<6} seed={seed}  "
        f"n={agg['n_trips']:<5} mean_wait={agg['mean_waiting_time']:7.2f}s"
    )
    return row


def evaluate(env, agent_type, model_dir, seeds, profiles, run_dir, metrics):
    """Evaluate one arm across the full seed x profile matrix."""
    agent = make_agent(agent_type, model_dir) if agent_type != STATIC else None
    rows = []
    print(f"[{agent_type}]")
    for profile in profiles:
        for seed in seeds:
            rows.append(run_one(env, agent, agent_type, seed, profile, run_dir, metrics))
    return rows


def write_summary(rows, path):
    with open(path, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=SUMMARY_FIELDS)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in SUMMARY_FIELDS})


def report(rows):
    """Print the mean +/- std table that architecture.md section 6 requires."""
    import statistics

    print()
    print("Three-way comparison (mean +/- std over seeds, from tripinfo.xml)")
    print(f"{'profile':<8}{'static':>18}{'tabular':>18}{'dqn':>18}")
    profiles = sorted({r["demand_profile"] for r in rows})
    for profile in profiles:
        cells = []
        for agent_type in AGENT_TYPES:
            vals = [
                r["mean_waiting_time"]
                for r in rows
                if r["agent_type"] == agent_type and r["demand_profile"] == profile
            ]
            if not vals:
                cells.append(f"{'n/a':>18}")
                continue
            if len(vals) == 1:
                cells.append(f"{vals[0]:>18.2f}")
            else:
                mean = statistics.mean(vals)
                std = statistics.stdev(vals)
                cells.append(f"{mean:>11.2f} +/-{std:<5.2f}")
        print(f"{profile:<8}" + "".join(cells))
    print()
    print("Lower mean_waiting_time is better. DQN and tabular are only")
    print("meaningful if they beat the static column.")


def main():
    parser = argparse.ArgumentParser(description="Three-way evaluation per architecture section 6.")
    parser.add_argument("--tabular-dir", required=True, help="runs/tabular/<ts> dir holding the trained model")
    parser.add_argument("--dqn-dir", required=True, help="runs/dqn/<ts> dir holding the trained model")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--profiles", nargs="+", default=["light", "heavy", "surge"])
    args = parser.parse_args()

    sumo_cfg = load_cfg("sumo.yaml")
    reward_cfg = load_cfg("reward.yaml")
    run_dir = new_run("evaluation")
    dump_yaml(
        {
            "sumo": sumo_cfg,
            "reward": reward_cfg,
            "evaluation": {"seeds": args.seeds, "profiles": args.profiles},
        },
        run_dir / "cfg_snapshot.yaml",
    )

    metrics = MetricsWriter(run_dir / "metrics.csv")
    env = TraciEnv(sumo_cfg, reward_cfg)
    rows = []
    try:
        model_dirs = {STATIC: None, TABULAR: args.tabular_dir, DQN: args.dqn_dir}
        for agent_type in AGENT_TYPES:
            rows.extend(
                evaluate(
                    env,
                    agent_type,
                    model_dirs[agent_type],
                    args.seeds,
                    args.profiles,
                    run_dir,
                    metrics,
                )
            )
    finally:
        metrics.close()
        env.close()

    # Written once, after all three arms, so no arm can overwrite another.
    write_summary(rows, run_dir / "summary.csv")
    report(rows)
    print(f"evaluation written to {run_dir}")


if __name__ == "__main__":
    main()
