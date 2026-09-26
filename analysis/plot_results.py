import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def plot_metric(df, metric, out_path):
    grouped = df.groupby(["agent_type", "demand_profile"])[metric].agg(["mean", "std", "count"])
    present = set(df["agent_type"].unique())
    # Only plot arms that actually appear, and centre the bars on the ticks.
    # Hardcoding three arms left the two-arm comparison sitting off-centre once
    # the tabular arm was dropped.
    agents = [a for a in ("static", "tabular", "dqn") if a in present]
    agents += sorted(present - set(agents))
    profiles = sorted(df["demand_profile"].unique())
    x = np.arange(len(profiles))
    n = len(agents)
    width = 0.8 / n
    fig, ax = plt.subplots(figsize=(10, 6))
    for i, agent in enumerate(agents):
        means = [grouped.loc[(agent, p), "mean"] if (agent, p) in grouped.index else np.nan for p in profiles]
        stds = [grouped.loc[(agent, p), "std"] if (agent, p) in grouped.index else np.nan for p in profiles]
        offset = (i - (n - 1) / 2) * width
        ax.bar(x + offset, means, width, yerr=stds, label=agent, capsize=3)
    ax.set_xticks(x)
    ax.set_xticklabels(profiles)
    ax.set_ylabel(f"mean {metric} (s, lower is better)")
    ax.set_title(f"{metric} by agent and demand profile (mean ± std)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    print(f"saved {out_path}  (arms: {', '.join(agents)})")


def main():
    parser = argparse.ArgumentParser(description="Plot evaluation summary CSV.")
    parser.add_argument("--summary", type=str, required=True, help="path to summary.csv")
    parser.add_argument("--outdir", type=str, default="analysis/plots")
    args = parser.parse_args()
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(args.summary)
    for metric in ["mean_waiting_time", "mean_time_loss", "mean_duration"]:
        plot_metric(df, metric, outdir / f"{metric}.png")


if __name__ == "__main__":
    main()