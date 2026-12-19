"""Summarize the matched Standard vs censored-likelihood PPO L3 continuation."""
from __future__ import annotations
import hashlib, json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/project_autonomy"
ARMS = {
    "standard": OUT / "training/L3/L3_standard_resume278528_plus16k",
    "censored": OUT / "training/L3/L3_censored_resume278528_plus16k",
}

def digest(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""): h.update(b)
    return h.hexdigest()

def episode_file(arm: str, stage: int, step: int):
    p = ARMS[arm] / "evaluations" / f"L{stage}_step{step:09d}_n16.json"
    return json.loads(p.read_text(encoding="utf-8"))

def main():
    result = {"experiment": "matched continuation of clipped-action likelihood correction",
              "status": "REJECTED_NO_L3_GAIN", "final_holdout_used": False,
              "hardware_lock_sha256": "a2f4547d1e30255e45f25d2d1678deba40c6e39a702ba40f5a61f1bef2510959",
              "source_step": 278528, "additional_steps_each_arm": 16384,
              "final_step": 294912, "training_seed": 2433001,
              "worker_allocation_per_rollout": [3,3,2,0],
              "paired_development_screens_only": True,
              "arms": {}, "paired_screens": {}}
    for arm, folder in ARMS.items():
        cfg=json.loads((folder/"run_config.json").read_text(encoding="utf-8"))
        chunk=json.loads((folder/"completed_chunk.json").read_text(encoding="utf-8"))
        ckpt=Path(chunk["final_checkpoint"])
        meta=json.loads((ckpt/"metadata.json").read_text(encoding="utf-8"))
        result["arms"][arm]=dict(checkpoint=str(ckpt),action_distribution=cfg["action_distribution"],
            optimizer_restored_exact=cfg["source_info"]["optimizer_restored_exact"],
            vecnormalize_source_sha256=cfg["source_info"]["source_vecnormalize_sha256"],
            model_sha256=digest(ckpt/"model.zip"),vecnormalize_sha256=digest(ckpt/"vecnormalize.pkl"),
            actual_additional_ppo_steps=chunk["additional_interactions"],
            elapsed_wall_s=chunk["elapsed_wall_s"],
            telemetry=meta.get("ppo_metrics",{}))
    for step in (286720,294912):
        result["paired_screens"][str(step)]={}
        for stage in range(4):
            packets={arm:episode_file(arm,stage,step) for arm in ARMS}
            a,b=packets["standard"]["episodes"],packets["censored"]["episodes"]
            if [r["seed"] for r in a] != [r["seed"] for r in b]:
                raise RuntimeError("nonpaired evaluation seeds")
            discord={"standard_capture_censored_collision":sum(x["capture"] and y["collision"] for x,y in zip(a,b)),
                     "standard_collision_censored_capture":sum(x["collision"] and y["capture"] for x,y in zip(a,b)),
                     "standard_capture_censored_timeout":sum(x["capture"] and y["timeout"] for x,y in zip(a,b)),
                     "standard_timeout_censored_capture":sum(x["timeout"] and y["capture"] for x,y in zip(a,b))}
            result["paired_screens"][str(step)][str(stage)]={
                "seed_base":packets["standard"]["seeds"][0],
                "episodes":16,"standard":packets["standard"]["summary"],
                "censored":packets["censored"]["summary"],"discordant_outcomes":discord}
    (OUT/"L3_CENSORED_LIKELIHOOD_CONTINUATION.json").write_text(
        json.dumps(result,indent=2,ensure_ascii=False,allow_nan=False),encoding="utf-8")
    lines=["# L3 clipped-action likelihood continuation", "",
      "## Setup", "",
      "The Standard and censored-diagonal-Gaussian PPO branches resumed their respective matched global-step 278,528 checkpoints. Both restored their own Adam optimizer, VecNormalize and worker RNG snapshots, then collected 16,384 new on-policy transitions under the original reward, unchanged task, 40D observation, 2D action and fixed 50% L3 worker allocation. The action correction changes only the probability density used for the clipped Gaussian actions; it does not change the executed-action mapping. MuJoCo episode state is reset at the rollout boundary because it is not serialized.", "",
      "## Development screens", "", "| Step | Course | Standard captures/collisions/timeouts | Censored captures/collisions/timeouts |", "|---:|---:|---:|---:|"]
    for step in (286720,294912):
        for stage in range(4):
            row=result["paired_screens"][str(step)][str(stage)]
            a,b=row["standard"],row["censored"]
            lines.append(f"| {step:,} | L{stage} | {a['captures']}/16 / {a['collisions']} / {a['timeouts']} | {b['captures']}/16 / {b['collisions']} / {b['timeouts']} |")
    lines += ["", "These 16-episode screens are for branch stopping and trend detection only. The current PPO gate is unchanged and no stage confirmation or final holdout was run.", "",
      "At the final screen, both policies produced 14/16 L3 captures and 2/16 target contacts. At the preceding screen, Standard was 14/16 with two contacts while censored was 12/16 with four. Across the two checks, censored likelihood did not reduce L3 contacts consistently. The earlier 64-episode frozen comparison showed similar L3 results but also did not establish stable L3 safety improvement.", "",
      "## Decision", "",
      "Stop the censored-likelihood continuation; retain its checkpoints and audit code as a tested, mathematically aligned PPO action-distribution variant, not a performance improvement. Do not promote either branch. L3 remains pending. Next work should use the recorded target-contact trajectories to test a structurally different PPO safety-credit mechanism rather than extending this action-distribution arm.", ""]
    (OUT/"L3_CENSORED_LIKELIHOOD_CONTINUATION.md").write_text("\n".join(lines),encoding="utf-8")
    print(json.dumps({"report":str(OUT/"L3_CENSORED_LIKELIHOOD_CONTINUATION.md"),
      "standard_L3_step286720":result["paired_screens"]["286720"]["3"]["standard"]["outcomes"],
      "censored_L3_step286720":result["paired_screens"]["286720"]["3"]["censored"]["outcomes"],
      "standard_L3_step294912":result["paired_screens"]["294912"]["3"]["standard"]["outcomes"],
      "censored_L3_step294912":result["paired_screens"]["294912"]["3"]["censored"]["outcomes"]},ensure_ascii=False))

if __name__=="__main__": main()
