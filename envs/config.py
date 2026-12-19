import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def load_config():
    # The configuration uses JSON syntax, which is a subset of YAML 1.2.
    return json.loads((ROOT / "configs/environment_config.yaml").read_text(encoding="utf-8"))
