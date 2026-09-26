"""Fixed-time control sweep: the bar a learned agent actually has to clear.

Why this exists
---------------
architecture.md section 3.6 mandates a 30s/30s fixed-time baseline. That
baseline turns out to be a weak comparator. Under the demand profiles used
here, a hand-tuned fixed program is several times better on every profile, so
"the agent beat the static baseline" is not by itself evidence that the agent
learned anything.

This is not hypothetical. The first full evaluation of this project reported
the DQN at 1.77s mean wait on the heavy profile against the static baseline's
29.58s, a 94% improvement. Probing the trained policy showed it switching on
359 of 360 decisions, and a fixed 5s/5s program scored 1.72s, beating the
trained agent. The apparent result was an artifact of switching as fast as the
5s decision interval allowed, not of adaptive control. See
architecture.md section 5.2 and traffic_light.min_green_seconds.

So the meaningful comparator is the best fixed-time program a compliant
controller could run: the best split whose every phase respects the minimum
green. This script regenerates the network once per split, runs each program
over the same seed x profile matrix as the agent evaluation, and reports the
best per profile.

Usage
-----
    python evaluation/fixed_time_control.py
    python evaluation/fixed_time_control.py --splits 10/10 20/20 40/20 --seeds 0 1 2

Metric is mean waitingTime over completed trips in tripinfo.xml, identical to
common/tripinfo.aggregate, so the numbers are directly comparable with
evaluation/evaluate.py.
"""

import argparse
import csv
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from common.config import Cfg, PROJECT_ROOT, dump_yaml, load_cfg
from common.run import new_run
from common.tripinfo import aggregate, parse_tripinfo

# The 30s/30s program architecture.md section 3.6 mandates, included so the
# mandated baseline and the best legal program appear in one table.
MANDATED_SPLIT = (30, 30)

# Sensible search space for a single intersection. Every phase must clear the
# minimum green or the split is rejected as illegal.
DEFAULT_SPLITS = [(10, 10), (20, 20), (30, 30), (40, 20), (50, 10)]

SUMMARY_FIELDS = [
    "ns_green",
    "ew_green",
    "cycle_seconds",
    "legal",
    "demand_profile",
    "seed",
    "n_trips",
    "mean_waiting_time",
    "mean_time_loss",
    "mean_duration",
    "total_waiting_time",
]


def build_network(sumo_cfg: Cfg, out_net: Path, phases, workdir: Path) -> Path:
    """Bake a two-phase fixed program into a fresh network.

    Note the flag: ``--tllogic-files``, not ``-x``. In SUMO 1.27 ``-x`` is not
    a synonym for it; netconvert silently ignores the argument and bakes its
    default 42s/3s program instead, which makes an edited signal program look
    like it had no effect at all. The assertion below exists so that class of
    silent failure cannot recur unnoticed.
    """
    sumo_dir = PROJECT_ROOT / Path(sumo_cfg.paths.network_file).parent
    ns_state, ew_state = list(sumo_cfg.traffic_light.green_phase_states)
    tls = workdir / "tls.logic.xml"
    tls.write_text(
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        f'<tlLogic id="{sumo_cfg.traffic_light.tls_id}" type="static" '
        'programID="fixed" offset="0">\n'
        f'    <phase duration="{phases[0][0]}" state="{ns_state}"/>\n'
        f'    <phase duration="{phases[1][0]}" state="{ew_state}"/>\n'
        "</tlLogic>\n",
        encoding="utf-8",
    )

    result = subprocess.run(
        [
            str(Path(sumo_cfg.paths.sumo_bin) / "netconvert.exe"),
            "-n", str(sumo_dir / "nodes.nod.xml"),
            "-e", str(sumo_dir / "edges.edg.xml"),
            "--tllogic-files", str(tls),
            "-o", str(out_net),
            "--no-turnarounds", "true",
            "--no-warnings", "true",
        ],
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        raise RuntimeError(f"netconvert failed:\n{result.stderr}")

    baked = re.findall(
        r'<phase duration="(\d+)"', out_net.read_text(encoding="utf-8")
    )
    wanted = [str(d) for d, _ in phases]
    if baked != wanted:
        raise RuntimeError(
            f"tlLogic was not applied: requested {wanted}, network has {baked}. "
            "The netconvert invocation is wrong, not the signal program."
        )
    return out_net


def run_fixed(sumo_cfg, net: Path, profile: str, seed: int, workdir: Path) -> Path:
    """Run one episode of a baked fixed program and return its tripinfo path."""
    exe = "sumo.exe" if sys.platform == "win32" else "sumo"
    tripinfo = workdir / f"tripinfo_{profile}_seed{seed}.xml"
    cfg = workdir / "control.sumocfg"
    route = PROJECT_ROOT / sumo_cfg.paths.route_template.format(profile=profile)
    cfg.write_text(
        '<configuration>\n'
        "  <input>\n"
        f'    <net-file value="{net.as_posix()}"/>\n'
        # <route-files> is the spelling SUMO 1.27 wants here; <route-file> is
        # rejected outright.
        f'    <route-files value="{route.as_posix()}"/>\n'
        "  </input>\n"
        f'  <time><begin value="0"/><end value="{sumo_cfg.sim.duration_seconds}"/>'
        f'<step-length value="{sumo_cfg.sim.step_length_seconds}"/></time>\n'
        '  <processing><ignore-route-errors value="true"/>'
        '<time-to-teleport value="-1"/></processing>\n'
        '  <report><no-step-log value="true"/>'
        f'<tripinfo-output value="{tripinfo.as_posix()}"/></report>\n'
        "</configuration>\n",
        encoding="utf-8",
    )
    result = subprocess.run(
        [
            str(Path(sumo_cfg.paths.sumo_bin) / exe),
            "-c", str(cfg),
            "--seed", str(seed),
        ],
        capture_output=True,
        text=True,
    )
    if not tripinfo.exists():
        raise RuntimeError(
            f"sumo failed (rc={result.returncode}) for {profile} seed {seed}:\n"
            f"{result.stderr[-1000:]}"
        )
    return tripinfo


def sweep(sumo_cfg, splits, seeds, profiles, run_dir: Path):
    min_green = float(sumo_cfg.traffic_light.min_green_seconds)
    rows = []
    for split in splits:
        phases = [(split[0], 0), (split[1], 0)]
        legal = all(d >= min_green for d, _ in phases)
        if not legal:
            print(
                f"  skipping {split[0]}/{split[1]}: a phase is shorter than the "
                f"{min_green:.0f}s minimum green, so no compliant controller "
                "could run it"
            )
            continue
        label = f"{split[0]}/{split[1]}"
        workdir = Path(tempfile.mkdtemp(prefix="fixed_time_"))
        try:
            net = build_network(sumo_cfg, workdir / "network.net.xml", phases, workdir)
            print(f"[fixed {label}] cycle {sum(split)}s")
            for profile in profiles:
                for seed in seeds:
                    tripinfo = run_fixed(sumo_cfg, net, profile, seed, workdir)
                    agg = aggregate(parse_tripinfo(tripinfo))
                    rows.append(
                        {
                            "ns_green": split[0],
                            "ew_green": split[1],
                            "cycle_seconds": sum(split),
                            "legal": True,
                            "demand_profile": profile,
                            "seed": seed,
                            **agg,
                        }
                    )
                    print(
                        f"  fixed   {profile:<6} seed={seed}  "
                        f"n={agg['n_trips']:<5} "
                        f"mean_wait={agg['mean_waiting_time']:7.2f}s"
                    )
        finally:
            shutil.rmtree(workdir, ignore_errors=True)
    return rows


def write_summary(rows, path: Path):
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=SUMMARY_FIELDS)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in SUMMARY_FIELDS})


def best_per_profile(rows):
    """Lowest mean wait per profile, over every legal split."""
    best = {}
    for profile in sorted({r["demand_profile"] for r in rows}):
        vals = [r for r in rows if r["demand_profile"] == profile]
        if not vals:
            continue
        by_split = {}
        for r in vals:
            key = f"{r['ns_green']}/{r['ew_green']}"
            by_split.setdefault(key, []).append(r["mean_waiting_time"])
        ranked = sorted(
            ((k, statistics.mean(v)) for k, v in by_split.items()), key=lambda kv: kv[1]
        )
        best[profile] = ranked[0]
    return best


def report(rows):
    print()
    print("Fixed-time programs (mean +/- std over seeds, from tripinfo.xml)")
    profiles = sorted({r["demand_profile"] for r in rows})
    labels = split_labels(rows)
    print(f"{'profile':<8}" + "".join(f"{lab:>18}" for lab in labels))
    for profile in profiles:
        grouped_vals = grouped(rows, profile)
        cells = []
        for lab in labels:
            vals = grouped_vals.get(lab, [])
            if not vals:
                cells.append(f"{'n/a':>18}")
            elif len(vals) > 1:
                cells.append(
                    f"{statistics.mean(vals):>11.2f} +/-{statistics.stdev(vals):<5.2f}"
                )
            else:
                cells.append(f"{vals[0]:>18.2f}")
        print(f"{profile:<8}" + "".join(cells))

    print()
    print("Best legal fixed program per profile. A learned agent is only")
    print("meaningful if it beats these, not merely the mandated 30/30:")
    for profile, (label, mean) in best_per_profile(rows).items():
        tag = " (mandated baseline)" if label == f"{MANDATED_SPLIT[0]}/{MANDATED_SPLIT[1]}" else ""
        print(f"  {profile:<8} {label:<8} {mean:7.2f}s{tag}")


def split_labels(rows):
    """Split labels in a stable order: mandated baseline first, then by cycle."""
    seen = {
        f"{r['ns_green']}/{r['ew_green']}"
        for r in rows
    }
    mandated = f"{MANDATED_SPLIT[0]}/{MANDATED_SPLIT[1]}"
    rest = sorted(
        (s for s in seen if s != mandated),
        key=lambda s: sum(int(p) for p in s.split("/")),
    )
    return ([mandated] if mandated in seen else []) + rest


def grouped(rows, profile):
    out = {}
    for r in rows:
        if r["demand_profile"] != profile:
            continue
        out.setdefault(f"{r['ns_green']}/{r['ew_green']}", []).append(
            r["mean_waiting_time"]
        )
    return out


def parse_split(text):
    ns, _, ew = text.partition("/")
    return (int(ns), int(ew))


def main():
    parser = argparse.ArgumentParser(
        description="Sweep legal fixed-time programs as the control baseline."
    )
    parser.add_argument(
        "--splits", nargs="+", type=parse_split, default=DEFAULT_SPLITS,
        help="phases as NS/EW seconds, e.g. 10/10 40/20",
    )
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument(
        "--profiles", nargs="+",
        default=["light", "heavy", "surge", "reversed"],
        help="reversed mirrors heavy with the axis imbalance flipped, so the "
             "control is measured where a fixed axis preference would collapse",
    )
    args = parser.parse_args()

    sumo_cfg = load_cfg("sumo.yaml")
    run_dir = new_run("fixed_time")
    dump_yaml(
        {
            "sumo": sumo_cfg,
            "control": {
                "splits": [f"{a}/{b}" for a, b in args.splits],
                "mandated_split": f"{MANDATED_SPLIT[0]}/{MANDATED_SPLIT[1]}",
                "seeds": args.seeds,
                "profiles": args.profiles,
            },
        },
        run_dir / "cfg_snapshot.yaml",
    )

    splits = list(args.splits)
    if MANDATED_SPLIT not in splits:
        splits.append(MANDATED_SPLIT)

    rows = sweep(sumo_cfg, splits, args.seeds, args.profiles, run_dir)
    write_summary(rows, run_dir / "summary.csv")
    report(rows)
    print(f"\ncontrol written to {run_dir}")


if __name__ == "__main__":
    main()
