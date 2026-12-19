"""Launch the evidence-triggered, one-factor L5 Gaussian-mean penalty branch."""
from __future__ import annotations
import os
from pathlib import Path

# Keep screening intentionally small; the final candidate evaluation is 64 paired episodes.
os.environ.setdefault("PROJECT_AUTONOMY_SCREEN_N", "4")

from project_autonomy import train_stage
from project_autonomy.frozen_candidate_screen import ROOT

SOURCE=ROOT/"outputs/project_autonomy/training/L5/v27_20261130_155459_L5_chunk004_from000589824/checkpoints/step_000606208"
train_stage.OUT=ROOT/"outputs/algorithm_v40/training"

if __name__=="__main__":
    train_stage.run(source=SOURCE,stage=5,passed=[0,1,2,3,4],steps=16384,
        seed=2433501,run_id="L5_action_mean_bound_penalty_001_from606208",
        resume=SOURCE,l3_hard_profile="near_dynamic_approach",action_mean_penalty_coef=0.01,
        historical_screen_interval_blocks=99)
