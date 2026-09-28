"""Render an animated GIF of the DQN agent controlling the intersection.

Headless and deterministic: SUMO runs through TraCI with no GUI, and the
intersection is drawn from the same 7-D snapshot the agent actually sees. That
matters more than it sounds -- a screen recording of sumo-gui shows cars, but
not *why* the signal changed, and the decision points (a queue building on one
axis while the other drains) are the entire claim of the project.

The GIF is not decoration. It is the falsifiable version of the claim: watch the
green follow the queues. On `surge` the demand is asymmetric, so a policy that
had merely learned "always favour north-south" would also look reasonable. The
`reversed` profile is the one that breaks that, so both are rendered.

Queue bar length is clamped to the state normalisation (20 veh) and shared
across frames, so bar height is comparable frame to frame and does not silently
rescale to flatter out a spike.
"""

import argparse
import csv
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.patches import FancyArrowPatch, Rectangle

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agent.dqn_agent import DQNAgent
from common.config import load_cfg
from env.traci_env import TraciEnv

# Lane order comes from sumo.yaml state.approach_edges, not from guesswork:
# N_in, S_in, E_in, W_in. A demo that mislabelled the approaches would quietly
# misrepresent which axis the agent was favouring.
APPROACHES = ["N", "S", "E", "W"]
AXIS_OF = {"N": 0, "S": 0, "E": 1, "W": 1}
GREEN, RED, AMBER, INK, PAPER = "#2fbf71", "#e5484d", "#f5a524", "#1c2733", "#f7f9fb"


def rollout(dqn_dir, profile, seed):
    """Run one greedy episode, recording a frame per agent decision.

    Returns (frames, stats). `stats` carries the policy-behaviour numbers the
    README quotes — NS green share, switch count, refused switches — so those
    claims are reproducible from a committed artefact instead of being
    observations from a terminal. These are TraCI-side quantities, deliberately
    kept out of evaluation/summary.csv, which is sourced only from tripinfo.xml.
    """
    agent = DQNAgent(load_cfg("dqn.yaml"))
    agent.load(Path(dqn_dir) / "model" / "agent.pt")
    env = TraciEnv(load_cfg("sumo.yaml"), load_cfg("reward.yaml"))
    state = env.reset(seed=seed, demand_profile=profile, passive=False)
    frames, done = [], False
    while not done:
        action = agent.select_action(state, eps=0.0)  # greedy, matching evaluate.py
        state, reward, done, info = env.step(action)
        frames.append(
            {
                "t": info["sim_time"],
                "phase": info["phase"],
                "queues": list(env._snap.queues),
                "elapsed": env._elapsed_phase,
                "wait": info["wait_time"],
                "blocked": info["switch_blocked"],
                "reward": reward,
            }
        )
    env.close()

    # Each decision represents one interval of the phase that was live at its
    # start, so the share of decisions spent in each phase is the time share.
    total = len(frames)
    ns = sum(1 for f in frames if f["phase"] == 0)
    switches = sum(
        1 for prev, cur in zip(frames, frames[1:]) if prev["phase"] != cur["phase"]
    )
    stats = {
        "profile": profile,
        "seed": seed,
        "decisions": total,
        "ns_green_share": round(ns / total, 4) if total else 0.0,
        "n_switches": switches,
        "n_blocked": sum(1 for f in frames if f["blocked"]),
        "mean_ns_queue": round(sum(f["queues"][0] + f["queues"][1] for f in frames) / total, 2) if total else 0.0,
        "mean_ew_queue": round(sum(f["queues"][2] + f["queues"][3] for f in frames) / total, 2) if total else 0.0,
    }
    return frames, stats


def draw_intersection(ax):
    """Top-down schematic: N up, E right, four single-lane approaches."""
    ax.set_xlim(-1.9, 1.9)
    ax.set_ylim(-1.9, 1.9)
    ax.set_aspect("equal")
    ax.axis("off")
    # Single-lane arms running into a central box.
    for name in APPROACHES:
        if name in ("N", "S"):
            x = -0.14 if name == "N" else 0.14
            y0, y1 = (1.0, 1.85) if name == "N" else (-1.0, -1.85)
            ax.add_patch(Rectangle((x - 0.11, min(y0, y1)), 0.22, abs(y1 - y0),
                                   fc="#dfe6ec", ec="none", zorder=1))
            ax.text(x, y1 + (0.1 if name == "N" else -0.1), name, ha="center",
                    va="bottom" if name == "N" else "top", fontsize=13,
                    fontweight="bold", color=INK)
        else:
            y = -0.14 if name == "W" else 0.14
            x0, x1 = (-1.0, -1.85) if name == "W" else (1.0, 1.85)
            ax.add_patch(Rectangle((min(x0, x1), y - 0.11), abs(x1 - x0), 0.22,
                                   fc="#dfe6ec", ec="none", zorder=1))
            ax.text(x1 + (0.1 if name == "E" else -0.1), y, name,
                    ha="left" if name == "E" else "right", va="center", fontsize=13,
                    fontweight="bold", color=INK)
    ax.add_patch(Rectangle((-0.32, -0.32), 0.64, 0.64, fc="#cfd8de", ec=INK,
                           lw=1.2, zorder=2))


def queue_bar(ax, name, length, active):
    """Queue drawn as traffic stacked outward from the stop line."""
    frac = min(length / 20.0, 1.0)
    if frac <= 0:
        return
    col = GREEN if active else RED
    n = max(1, int(round(frac * 9)))
    for i in range(n):
        d = 0.10 + i * 0.085
        if name == "N":
            ax.add_patch(Rectangle((-0.14 - 0.09, 1.0 + d), 0.18, 0.07, fc=col,
                                   ec="none", alpha=0.95, zorder=3))
        elif name == "S":
            ax.add_patch(Rectangle((0.14 - 0.09, -1.0 - d), 0.18, 0.07, fc=col,
                                   ec="none", alpha=0.95, zorder=3))
        elif name == "W":
            ax.add_patch(Rectangle((-1.0 - d, -0.14 - 0.09), 0.07, 0.18, fc=col,
                                   ec="none", alpha=0.95, zorder=3))
        else:
            ax.add_patch(Rectangle((1.0 + d, 0.14 - 0.09), 0.07, 0.18, fc=col,
                                   ec="none", alpha=0.95, zorder=3))


def signal_head(ax, name, active, blocked):
    """The lamp itself, plus an arrow showing which movement is released."""
    col = GREEN if active else RED
    if name == "N":
        px, py = -0.14, 0.86
    elif name == "S":
        px, py = 0.14, -0.86
    elif name == "W":
        px, py = -0.86, -0.14
    else:
        px, py = 0.86, 0.14
    ax.add_patch(plt.Circle((px, py), 0.075, fc=col, ec="white", lw=1.1, zorder=5))
    if active:
        start = (px, py)
        end = {
            "N": (px, 0.42), "S": (px, -0.42),
            "W": (-0.42, py), "E": (0.42, py),
        }[name]
        ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=13,
                                     lw=1.8, color=col, zorder=4))
    if blocked and active:
        ax.text(px, py - 0.17, "hold", ha="center", va="top", fontsize=6.5,
                color=AMBER, fontweight="bold", zorder=6)


def render(frames, profile, out_path, fps, min_green, title_suffix=""):
    fig, (ax_map, ax_t) = plt.subplots(
        1, 2, figsize=(11.5, 5.6), gridspec_kw={"width_ratios": [1.05, 1]}
    )
    fig.patch.set_facecolor(PAPER)
    times = [f["t"] for f in frames]
    waits = [f["wait"] for f in frames]
    vmax = max(waits) * 1.05 if max(waits) > 0 else 1.0

    def update(i):
        for ax in (ax_map, ax_t):
            ax.clear()
        f = frames[i]
        ax_map.set_facecolor(PAPER)
        draw_intersection(ax_map)
        phase_label = "N-S green" if f["phase"] == 0 else "E-W green"
        for j, name in enumerate(APPROACHES):
            active = AXIS_OF[name] == f["phase"]
            queue_bar(ax_map, name, f["queues"][j], active)
            signal_head(ax_map, name, active, f["blocked"] and active)
        ax_map.set_title(
            f"t = {f['t']:.0f}s   |   {phase_label}   |   green for {f['elapsed']:.0f}s"
            f" / {min_green:.0f}s min",
            fontsize=10, color=INK, fontweight="bold", pad=8,
        )

        ax_t.set_facecolor(PAPER)
        ax_t.plot(times, waits, color=INK, lw=1.5)
        ax_t.fill_between(times, waits, color="#4a90d9", alpha=0.18)
        ax_t.scatter([f["t"]], [f["wait"]], s=34, color=AMBER, zorder=5)
        ax_t.set_xlim(0, times[-1])
        ax_t.set_ylim(0, vmax)
        ax_t.set_xlabel("simulated seconds", fontsize=9, color=INK)
        ax_t.set_ylabel("cumulative waiting (veh·s)", fontsize=9, color=INK)
        ax_t.grid(alpha=0.25, lw=0.6)
        ax_t.set_title(f"cumulative waiting  |  {profile} demand{title_suffix}",
                       fontsize=10, color=INK, fontweight="bold")
        for s in ax_t.spines.values():
            s.set_color("#c9d3da")
        (line,) = ax_t.plot([], [], color=AMBER, lw=1.2, ls="--")
        return ()

    anim = FuncAnimation(fig, update, frames=len(frames), interval=1000 / fps)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    anim.save(out_path, writer=PillowWriter(fps=fps))
    plt.close(fig)
    print(f"saved {out_path}  ({len(frames)} frames, {len(frames)/fps:.0f}s playback)")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dqn-dir", required=True, help="runs/dqn/<ts> holding the model")
    ap.add_argument("--profiles", nargs="+", default=["surge", "reversed"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--outdir", default="analysis/demo")
    ap.add_argument("--fps", type=int, default=6)
    ap.add_argument("--max-frames", type=int, default=220,
                    help="cap frames so the GIF stays watchable; the sim runs to "
                         "completion regardless, only sampling is thinned")
    args = ap.parse_args()

    min_green = float(load_cfg("sumo.yaml").traffic_light.get("min_green_seconds", 0.0) or 0.0)
    stats_rows = []
    for profile in args.profiles:
        frames, stats = rollout(args.dqn_dir, profile, args.seed)
        stats_rows.append(stats)
        if len(frames) > args.max_frames:
            idx = np.linspace(0, len(frames) - 1, args.max_frames).round().astype(int)
            frames = [frames[j] for j in idx]
        render(frames, profile, Path(args.outdir) / f"dqn_{profile}.gif",
               args.fps, min_green)

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    stats_path = outdir / "demo_stats.csv"
    with open(stats_path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(stats_rows[0].keys()))
        writer.writeheader()
        writer.writerows(stats_rows)
    print(f"saved {stats_path}")


if __name__ == "__main__":
    main()
