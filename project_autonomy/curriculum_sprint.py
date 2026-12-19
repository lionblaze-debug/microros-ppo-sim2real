"""Resume the sprint, promoting only after independently confirmed course gates."""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

from project_autonomy.acceptance import minimum_captures, passes_counts

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/project_autonomy"
STATE = ROOT / "PROJECT_STATE.json"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def run(module, *args, allowed=(0,)):
    env = dict(os.environ, PROJECT_AUTONOMY_SCREEN_N="4")
    child = subprocess.run([sys.executable, "-u", "-m", f"project_autonomy.{module}", *map(str, args)],
                           cwd=ROOT, env=env, check=False)
    if child.returncode not in allowed:
        raise RuntimeError(f"{module} exited with code {child.returncode}")


def evaluate(checkpoint, stage, directory, stages, invisible=False):
    args = ["--checkpoint", checkpoint, "--name", checkpoint.name, "--output-dir", directory,
            "--seed-base", 7_300_000, "--episodes", 64, "--workers", 6, "--stages", *stages]
    run("evaluate_locked_checkpoint_retention", *args, *(["--include-l2-invisible"] if invisible else []))
    return read(directory / f"{checkpoint.name}_L{stage}_n64.json")["summary"]


def qualifies(summary):
    return passes_counts(summary, 64)


def train(stage, source, run_id, steps, resume=False):
    args = ["--source", source, "--stage", stage, "--passed", *range(stage),
            "--run-id", run_id, "--steps", steps, "--historical-screen-interval-blocks", 4,
            "--stop-after-catastrophic-screens", 2]
    if resume:
        args += ["--resume", source]
    if stage == 3:
        args += ["--current-workers", 3, "--hard-worker", 2, "--l3-hard-profile", "dynamic_braking"]
    run("train_stage", *args)
    folder = OUT / "training" / f"L{stage}" / run_id
    result = read(folder / "completed_chunk.json")
    final = Path(result["final_checkpoint"])
    history = read(folder / "training_history.json")
    other = [r for r in history if Path(r["checkpoint"]) != final]
    if not other:
        return [final]
    def screen_rank(row):
        s = row["evaluations"][str(stage)]["summary"]
        return s["captures"], -s["collisions"], -s["stopped_fraction"]
    best_adjacent = Path(max(other, key=screen_rank)["checkpoint"])
    return [final, best_adjacent]


def try_candidate(checkpoint, stage, root):
    branch = checkpoint.parent.parent.name
    directory = root / f"L{stage}_{branch}_{checkpoint.name}"
    current = evaluate(checkpoint, stage, directory, [stage])
    print(f"L{stage} {checkpoint.name}: {current['captures']}/64 captures, "
          f"{current['collisions']}/64 collisions", flush=True)
    if not qualifies(current):
        return current, False
    evaluate(checkpoint, 0, directory, range(stage), invisible=True)
    labels = [f"L{course}" for course in range(stage)] + ["L2_invisible"]
    if any(not qualifies(read(directory / f"{checkpoint.name}_{label}_n64.json")["summary"]) for label in labels):
        print(f"L{stage} {checkpoint.name}: development retention failed", flush=True)
        return current, False
    confirmation = directory / "confirmation"
    if not (confirmation / "RESULT.json").exists():
        run("confirm_l3_candidate", "--stage", stage, "--checkpoint", checkpoint,
            "--development", directory, "--output", confirmation, "--workers", 6, allowed=(0, 1))
    result = read(confirmation / "RESULT.json")
    return current, result["passed"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", required=True)
    parser.add_argument("--l3-candidates", nargs="+", type=Path, required=True)
    parser.add_argument("--extra-l3-blocks", type=int, default=1)
    parser.add_argument("--max-stage-blocks", type=int, default=2)
    parser.add_argument("--baseline-development", type=Path)
    args = parser.parse_args()
    root = OUT / "candidate_screens" / args.tag
    state = read(STATE)
    if state["training"]["active"]:
        raise RuntimeError("another training run is active")
    for stage in range(state["current_stage"], 8):
        state = read(STATE)
        if stage == 7 and 7 in state["passed_stages"]:
            run("sprint_final_holdout", allowed=(0, 1))
            return
        if state["current_stage"] != stage or state["passed_stages"] != list(range(stage)):
            raise RuntimeError("course gates are out of sequence")
        source = Path(state["training"]["current_checkpoint"])
        attempts = args.extra_l3_blocks if stage == 3 else args.max_stage_blocks
        candidates = args.l3_candidates if stage == 3 else []
        best_rank = None
        best = source
        if stage == 3 and args.baseline_development:
            baseline = read(args.baseline_development)
            summary = baseline["summary"]
            best = Path(baseline["checkpoint"])
            best_rank = (summary["captures"] >= minimum_captures(64), -summary["collisions"], summary["captures"])
        advanced = False
        for index in range(len(candidates) + attempts):
            if index < len(candidates):
                shortlist = [candidates[index]]
            else:
                shortlist = train(stage, best, f"{args.tag}_L{stage}_block{index:02d}",
                                  32768 if stage == 3 else 65536, resume=(stage == 3 or index > 0))
            for checkpoint in shortlist:
                summary, advanced = try_candidate(checkpoint.resolve(), stage, root)
                if advanced:
                    break
                rank = (summary["captures"] >= minimum_captures(64), -summary["collisions"], summary["captures"])
                if best_rank is None or rank >= best_rank:
                    best, best_rank = checkpoint, rank
            if advanced:
                break
        if not advanced:
            state = read(STATE)
            state["training"].update(current_checkpoint=str(best.resolve()),
                                     next_action=f"L{stage} development below gate; inspect recorded failures")
            state["current_status"] = f"L{stage} sprint budget complete; promotion pending"
            temp = STATE.with_suffix(".sprint.tmp")
            temp.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")
            temp.replace(STATE)
            print(f"L{stage} stays locked after the configured sprint budget", flush=True)
            return
    run("sprint_final_holdout", allowed=(0, 1))


if __name__ == "__main__":
    main()
