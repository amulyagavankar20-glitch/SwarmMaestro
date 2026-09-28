"""Pool several evaluation runs into one summary CSV.

Each evaluation run is a separate *training* run of the same agent, evaluated
on the same seed/profile matrix. Pooling them is what makes the reported std
include training-run variance, which on this project is an order of magnitude
larger than evaluation-seed variance (heavy: 1.06s across runs vs 0.16s within
a run). Plotting one run's summary.csv silently understates the spread.

Static rows are identical in every run because the baseline does not depend on
training, so they are de-duplicated to a single copy; otherwise pooling would
triple-count the baseline and shrink its apparent variance.
"""

import argparse
import pandas as pd

# Columns to pool are whatever the evaluation run wrote, minus the bookkeeping
# this script adds. A previous version kept a hardcoded METRICS list that
# included a "switches" column summary.csv never had; the constant was dead code
# and would have misdescribed the schema to the next reader. summary.csv is
# tripinfo-sourced by design, so policy-behaviour columns such as switch counts
# live in analysis/demo/demo_stats.csv instead.
EXCLUDED = ("source_run", "std", "count")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--summary", nargs="+", required=True,
        help="one or more evaluation summary.csv paths, one per training run",
    )
    parser.add_argument(
        "--out", required=True,
        help="path for the pooled per-observation CSV, in the same shape "
             "analysis/plot_results.py consumes",
    )
    args = parser.parse_args()

    frames = []
    for path in args.summary:
        df = pd.read_csv(path)
        df["source_run"] = path
        frames.append(df)
    pooled = pd.concat(frames, ignore_index=True)

    non_static = pooled[pooled["agent_type"] != "static"]
    static = pooled[pooled["agent_type"] == "static"].drop_duplicates(
        subset=[c for c in pooled.columns if c not in EXCLUDED]
    )
    pooled = pd.concat([non_static, static], ignore_index=True).sort_values(
        ["demand_profile", "agent_type", "source_run"]
    )

    # Per-observation rows, so plot_results.py's groupby(mean, std) sees one
    # row per training run x evaluation seed and computes the pooled spread
    # itself. Writing pre-aggregated means here would collapse std to NaN.
    pooled.drop(columns=["std", "count"], errors="ignore").to_csv(args.out, index=False)

    print(f"pooled {len(args.summary)} runs -> {args.out}")
    for (agent, profile), grp in pooled.groupby(["agent_type", "demand_profile"]):
        w = grp["mean_waiting_time"]
        print(f"  {agent:<8} {profile:<10} wait={w.mean():6.2f} +/- {w.std():5.2f} "
              f"(n={len(w)}, runs={grp['source_run'].nunique()})")


if __name__ == "__main__":
    main()
