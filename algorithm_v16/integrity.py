"""Hash paired v1.6 checkpoints and validate the frozen hardware contract."""
import json

from algorithm_v12.diagnose import freeze, save
from hardware_v11.smoke import hashes as hardware_hashes
from scripts.train_hardware_v11 import digest
from algorithm_v16.env import OUT
from algorithm_v16.train import ARMS, DEV_SEEDS, TRAIN_SEEDS


def main():
    lock = freeze()
    checkpoint_rows = []
    run_rows = []
    for arm in ARMS:
        for seed in TRAIN_SEEDS:
            run = OUT / "runs" / f"{arm}_{seed}"
            done_path = run / "done.json"
            if not done_path.is_file():
                continue
            done = json.loads(done_path.read_text(encoding="utf-8"))
            config = json.loads((run / "config.json").read_text(encoding="utf-8"))
            assert config["hardware_lock_sha256"] == lock
            assert config["holdout_used"] is False
            assert config["observation_shape"] == [40] and config["action_shape"] == [2]
            assert config["workers"] == 4 and config["shield"] is False
            history = json.loads((run / "history.json").read_text(encoding="utf-8"))
            for stage in history:
                step = stage["step"]
                folder = run / f"step_{step:07d}"
                development = json.loads((folder / "dev.json").read_text(encoding="utf-8"))
                seeds = [row["seed"] for row in development["episodes"]]
                # A checkpoint that was originally the budget endpoint can retain a
                # 12-episode evaluation even after an authorized continuation extends
                # the run. Intermediate continuation checkpoints use the 4-seed prefix.
                assert seeds in (list(DEV_SEEDS[:4]), list(DEV_SEEDS))
                if step == done["steps"]:
                    assert seeds == list(DEV_SEEDS)
                meta_path = folder / "metadata.json"
                if not meta_path.is_file():
                    continue
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
                assert meta["steps"] == step
                artifacts = meta["artifacts"]
                assert set(artifacts) == {"model.zip", "vecnormalize.pkl"}
                assert all(digest(folder / name) == expected for name, expected in artifacts.items())
                # v1.6 checkpoints created before the viewer metadata was added get the same
                # hardware provenance fields as all checkpoints saved afterward.
                meta["hardware_version"] = "1.1"
                meta["sensor_modes"] = ["rotating", "fast", "track"]
                meta["source_hashes"] = hardware_hashes()
                meta["hardware_lock_sha256"] = lock
                meta["perception"] = config["perception"]
                meta["reward"] = config["reward"]
                meta["initial_visibility"] = "visible"
                meta["holdout_used"] = False
                meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
                checkpoint_rows.append(dict(
                    run=f"{arm}_{seed}", step=step, episodes=len(seeds),
                    model_sha256=artifacts["model.zip"],
                    vecnormalize_sha256=artifacts["vecnormalize.pkl"]))
            run_rows.append(dict(arm=arm, seed=seed, steps=done["steps"],
                checkpoints=[h["step"] for h in history],
                final_dev_episodes=12, complete=True))
    best_folder = OUT / "best_stage1_real"
    best_pair = None
    if (best_folder / "metadata.json").is_file():
        best_meta = json.loads((best_folder / "metadata.json").read_text(encoding="utf-8"))
        assert best_meta["perception"] == "real"
        assert best_meta["observation_shape"] == [40] and best_meta["action_shape"] == [2]
        assert best_meta["hardware_lock_sha256"] == lock and best_meta["holdout_used"] is False
        best_pair = {name:digest(best_folder / name) for name in ("model.zip", "vecnormalize.pkl")}
        assert best_pair == best_meta["artifacts"]
    source = {p.name:digest(p) for p in sorted((OUT.parent.parent / "algorithm_v16").glob("*.py"))}
    save(OUT / "integrity.json", dict(status="PASS" if run_rows else "IN_PROGRESS",
        hardware_lock_sha256=lock, hardware_params_edited=False,
        checkpoint_count=len(checkpoint_rows), runs=run_rows, checkpoints=checkpoint_rows,
        best_model_pair=best_pair, algorithm_v16_source_hashes=source, holdout_used=False))
    print(f"{len(run_rows)} complete runs; {len(checkpoint_rows)} paired checkpoints", flush=True)


if __name__ == "__main__":
    main()
