import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from common.config import dump_yaml, load_cfg
from common.run import MetricsWriter, new_run
from common.tripinfo import aggregate, parse_tripinfo
from env.traci_env import TraciEnv


def run_static(seeds, profiles, run_dir):
    sumo_cfg = load_cfg("sumo.yaml")
    reward_cfg = load_cfg("reward.yaml")
    env = TraciEnv(sumo_cfg, reward_cfg)
    writer = MetricsWriter(run_dir / "metrics.csv")
    summary_rows = []
    for profile in profiles:
        for seed in seeds:
            tripinfo = run_dir / f"tripinfo_{profile}_seed{seed}.xml"
            env.reset(seed=seed, demand_profile=profile, tripinfo_path=tripinfo, passive=True)
            done = False
            while not done:
                _, reward, done, info = env.step(0)
                writer.write(
                    {
                        "episode": 0,
                        "step": info["episode_step"],
                        "wait_time": info["wait_time"],
                        "queue_length": info["queue_length"],
                        "reward": reward,
                        "seed": seed,
                        "demand_profile": profile,
                        "agent_type": "static",
                    }
                )
            env.close()
            rows = parse_tripinfo(tripinfo)
            agg = aggregate(rows)
            agg.update({"seed": seed, "demand_profile": profile, "agent_type": "static"})
            summary_rows.append(agg)
            print(f"static {profile} seed={seed}: {agg}")
    writer.close()
    with open(run_dir / "summary.csv", "w", newline="") as fh:
        fieldnames = list(summary_rows[0].keys())
        dw = csv.DictWriter(fh, fieldnames=fieldnames)
        dw.writeheader()
        dw.writerows(summary_rows)


def main():
    parser = argparse.ArgumentParser(description="Run static fixed-timing baseline (60s/50-50).")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--profiles", type=str, nargs="+", default=["light", "heavy", "surge"])
    args = parser.parse_args()
    run_dir = new_run("static")
    dump_yaml({"seeds": args.seeds, "profiles": args.profiles}, run_dir / "cfg_snapshot.yaml")
    run_static(args.seeds, args.profiles, run_dir)
    print(f"static baseline written to {run_dir}")


if __name__ == "__main__":
    main()