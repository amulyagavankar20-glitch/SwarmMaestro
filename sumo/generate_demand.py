"""Reproducible demand generation for the SwarmMaestro single intersection.

Why this exists instead of plain ``randomTrips.py``
---------------------------------------------------
``randomTrips.py`` samples origin/destination pairs roughly uniformly, which
splits demand almost evenly between the north-south and east-west axes. Under
balanced demand a 50/50 fixed-time program (architecture.md section 3.6) is
already close to optimal, so there is very little headroom for an adaptive
agent and the three-way comparison in section 6 cannot demonstrate anything.

This generator applies a deliberate *axis imbalance*: a configurable share of
trips is assigned to the north-south axis, which is what creates real queues
on the dominant axis under a fixed 50/50 program. That is the scenario where
adaptive control genuinely pays, and therefore the scenario the project needs
in order to test its own thesis in section 1.1.

Output is plain ``<trip>`` elements with ``from``/``to`` edges; SUMO infers the
route, exactly as ``randomTrips.py`` does. U-turns are excluded because
``network.net.xml`` was built with ``--no-turnarounds true``.

Usage
-----
    python sumo/generate_demand.py --profile light
    python sumo/generate_demand.py --profile all

Every profile is fully determined by ``--seed``, so demand is reproducible
across runs and machines.
"""

from __future__ import annotations

import argparse
import random
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

# Approach (incoming) edges and their matching departure (outgoing) edges.
# The pairing below is only used for validation; destinations are drawn from
# the opposing axis so that no trip is a U-turn.
IN_EDGES = ("N_in", "S_in", "E_in", "W_in")
OUT_EDGES = ("N_out", "S_out", "E_out", "W_out")

NS_AXIS_IN = ("N_in", "S_in")
NS_AXIS_OUT = ("N_out", "S_out")
EW_AXIS_IN = ("E_in", "W_in")
EW_AXIS_OUT = ("E_out", "W_out")


@dataclass(frozen=True)
class Profile:
    """One demand scenario.

    Attributes
    ----------
    name:
        Profile name, used for the output filename ``routes_<name>.rou.xml``.
    trips:
        Total number of vehicles to insert. architecture.md section 10
        mandates at least 1000 background vehicles, so every profile here
        clears that floor.
    begin, end:
        Departure window in seconds. A narrow window inside a long
        simulation is what makes ``surge`` a genuine burst rather than just
        a heavier version of ``heavy``.
    ns_share:
        Fraction of trips placed on the north-south axis, which carries the
        heavier demand and therefore dominates the signal demand.
    seed:
        RNG seed, fixed per profile so runs are reproducible.
    """

    name: str
    trips: int
    begin: float
    end: float
    ns_share: float
    seed: int


# Every profile clears the 1000-vehicle floor from architecture.md section 10.
# Capacities were measured empirically against the static 60s/50-50 program:
# roughly 2500-3000 veh/h total before the intersection saturates.
PROFILES = {
    # TRAINING demand. architecture.md section 6 requires that the evaluation
    # profiles were "none seen during training", so training needs its own
    # profile that is deliberately disjoint from light/heavy/surge. Its
    # intensity sits between light and heavy and it shares the axis imbalance
    # that makes adaptive control worthwhile, so the agent learns a policy
    # that transfers rather than one tuned to a single evaluation file.
    "train": Profile("train", trips=1500, begin=0.0, end=1800.0, ns_share=0.70, seed=7),
    # Steady, under saturation. Enough queueing to be informative, but not so
    # much that it oversaturates. Held out for evaluation.
    "light": Profile("light", trips=1200, begin=0.0, end=1800.0, ns_share=0.65, seed=1),
    # Sustained overload of the dominant axis. Under a fixed 50/50 split the
    # north-south queue never clears, which is exactly the headroom an
    # adaptive agent can exploit. Held out for evaluation.
    "heavy": Profile("heavy", trips=1800, begin=0.0, end=1800.0, ns_share=0.78, seed=2),
    # A burst: nothing much before 600s, then a dense wave, then it clears.
    # Held out for evaluation.
    "surge": Profile("surge", trips=1500, begin=600.0, end=1500.0, ns_share=0.78, seed=3),
    # The mirror of `heavy`: identical volume, identical departure window and
    # the SAME RNG SEED, with the axis imbalance flipped (0.78 north-south
    # becomes 0.22, so east-west carries the load instead).
    #
    # This exists to settle whether the agent is genuinely adaptive. Every
    # other profile is north-south heavy, so beating a fixed program on all of
    # them is equally consistent with "learned to give north-south more green",
    # which is a single constant and not adaptive control at all. A policy that
    # has learned an actual response to queue pressure should do well here too,
    # because the pressure has moved to the other axis. A policy that has
    # learned a fixed preference should fall apart, since 40/20 north-south
    # green is now badly wrong.
    #
    # Sharing heavy's seed keeps the random stream aligned, so this is a paired
    # comparison and the axis is the only variable that changes.
    "reversed": Profile("reversed", trips=1800, begin=0.0, end=1800.0, ns_share=0.22, seed=2),
}


def build_trips(profile: Profile) -> list[ET.Element]:
    """Build the ``<trip>`` elements for one profile."""
    rng = random.Random(profile.seed)
    span = profile.end - profile.begin
    trips: list[ET.Element] = []

    for i in range(profile.trips):
        # Departures are spread evenly across the window with a small jitter,
        # so the stream is smooth rather than clumped into artificial
        # per-second batches.
        depart = profile.begin + span * (i / profile.trips) + rng.uniform(0.0, span / profile.trips)

        if rng.random() < profile.ns_share:
            source = rng.choice(NS_AXIS_IN)
            destination = rng.choice(EW_AXIS_OUT)
        else:
            source = rng.choice(EW_AXIS_IN)
            destination = rng.choice(NS_AXIS_OUT)

        trips.append(
            ET.Element(
                "trip",
                {
                    "id": f"{profile.name}_{i}",
                    "depart": f"{depart:.2f}",
                    "from": source,
                    "to": destination,
                },
            )
        )

    return trips


def write_profile(profile: Profile, outdir: Path) -> Path:
    """Write one profile's route file and return its path."""
    root = ET.Element("routes")
    for trip in build_trips(profile):
        root.append(trip)

    outdir.mkdir(parents=True, exist_ok=True)
    path = outdir / f"routes_{profile.name}.rou.xml"

    tree = ET.ElementTree(root)
    ET.indent(tree, space="    ")
    tree.write(path, encoding="UTF-8", xml_declaration=True)

    return path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--profile",
        default="all",
        choices=[*PROFILES, "all"],
        help="which demand profile to generate (default: all)",
    )
    parser.add_argument(
        "--outdir",
        default=str(Path(__file__).resolve().parent),
        help="directory to write routes_<name>.rou.xml into (default: this script's dir)",
    )
    args = parser.parse_args()

    outdir = Path(args.outdir)
    selected = PROFILES.values() if args.profile == "all" else (PROFILES[args.profile],)

    for profile in selected:
        path = write_profile(profile, outdir)
        print(
            f"{profile.name:<6} trips={profile.trips:<5} "
            f"window={profile.begin:.0f}-{profile.end:.0f}s "
            f"ns_share={profile.ns_share:.2f} seed={profile.seed}  -> {path.name}"
        )


if __name__ == "__main__":
    main()
