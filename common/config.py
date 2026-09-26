import sys
from pathlib import Path

import yaml


class Cfg(dict):
    def __getattr__(self, key):
        try:
            value = self[key]
        except KeyError:
            raise AttributeError(key)
        if isinstance(value, dict):
            return Cfg(value)
        if isinstance(value, list):
            return [Cfg(v) if isinstance(v, dict) else v for v in value]
        return value

    def __setattr__(self, key, value):
        self[key] = value


PROJECT_ROOT = Path(__file__).resolve().parent.parent


def load_cfg(name_or_path) -> Cfg:
    path = Path(name_or_path)
    if not path.exists():
        path = PROJECT_ROOT / "configs" / path.name
    if not path.exists():
        raise FileNotFoundError(f"Config not found: {path}")
    with open(path, "r", encoding="utf-8") as fh:
        return Cfg(yaml.safe_load(fh))


def dump_yaml(data, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        yaml.safe_dump(dict(data), fh, sort_keys=False)