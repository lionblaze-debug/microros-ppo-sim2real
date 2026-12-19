import argparse
import json

from envs.config import ROOT
from scripts.train import sha

FROZEN = ROOT/"outputs/v1.1/frozen_v1.0.json"


def snapshot():
    folders = ("assets", "configs", "envs", "sensors", "deployment", "scripts", "docs",
               "outputs/eval", "outputs/runs", "outputs/models", "outputs/tests")
    files = {ROOT/"README.md", ROOT/".gitignore"}
    for folder in folders:
        files.update(p for p in (ROOT/folder).rglob("*") if p.is_file() and "__pycache__" not in p.parts)
    return {p.relative_to(ROOT).as_posix():sha(p) for p in sorted(files)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    current = snapshot()
    if args.verify:
        expected = json.loads(FROZEN.read_text(encoding="utf-8"))
        changed = [p for p in expected.keys() | current.keys() if expected.get(p) != current.get(p)]
        if changed:
            raise SystemExit(f"Changed v1.0 files: {changed}")
        print(f"Verified {len(expected)} v1.0 files")
    else:
        FROZEN.parent.mkdir(parents=True, exist_ok=True)
        with FROZEN.open("x", encoding="utf-8") as out:
            json.dump(current, out, indent=2, ensure_ascii=False)
        print(f"Recorded {len(current)} v1.0 files")
