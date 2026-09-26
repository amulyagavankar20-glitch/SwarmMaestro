import csv
import datetime as dt
from pathlib import Path

from common.config import PROJECT_ROOT, dump_yaml

METRICS_COLUMNS = [
    "episode",
    "step",
    "wait_time",
    "queue_length",
    "reward",
    "seed",
    "demand_profile",
    "agent_type",
]


def new_run(agent_type):
    base = PROJECT_ROOT / "runs" / agent_type
    stamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = base / stamp
    (run_dir / "model").mkdir(parents=True, exist_ok=True)
    return run_dir


class MetricsWriter:
    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._fh = open(self.path, "w", newline="")
        self._writer = csv.DictWriter(self._fh, fieldnames=METRICS_COLUMNS)
        self._writer.writeheader()

    def write(self, row):
        self._writer.writerow({k: row.get(k, "") for k in METRICS_COLUMNS})

    def close(self):
        self._fh.close()