"""Freeze candidate/config before assigning an independent stage-confirmation set."""
import hashlib
import json
from pathlib import Path

from project_autonomy.acceptance import minimum_captures, maximum_collisions

from project_autonomy.frozen_candidate_screen import CANDIDATES, ROOT

OUT = ROOT/"outputs"/"project_autonomy"
LOCK_SHA = "a2f4547d1e30255e45f25d2d1678deba40c6e39a702ba40f5a61f1bef2510959"


def sha(p):
    h=hashlib.sha256()
    with Path(p).open("rb") as f:
        for b in iter(lambda:f.read(1<<20),b""):h.update(b)
    return h.hexdigest()


def main():
    audit=json.loads((OUT/"CANDIDATE_SCREEN_AUDIT.json").read_text(encoding="utf-8"))
    name=audit.get("selected_for_confirmation")
    if name not in CANDIDATES:
        raise RuntimeError("No candidate passed both development screens")
    row=next(r for r in audit["candidates"] if r["candidate"]==name)
    if row["status"]!="SCREEN_PASS" or not row["optimizer_sidecar"] or not row["vecnormalize"]:
        raise RuntimeError("Candidate missing both course screens or paired resumable state")
    checkpoint=CANDIDATES[name]
    meta=json.loads((checkpoint/"metadata.json").read_text(encoding="utf-8"))
    if meta.get("hardware_lock_sha256")!=LOCK_SHA or meta.get("obs_dim",meta.get("observation_dim"))!=40 or meta.get("action_dim")!=2:
        raise RuntimeError("Candidate hardware/interface metadata does not match locked project")
    result={"candidate":name,"checkpoint":str(checkpoint),"global_step":int(meta.get("global_step",meta.get("global_step_expected",-1))),
        "hardware_lock_sha256":LOCK_SHA,"observation_dim":40,"action_dim":2,"control_hz":20,
        "model_sha256":sha(checkpoint/"model.zip"),"vecnormalize_sha256":sha(checkpoint/"vecnormalize.pkl"),
        "optimizer_sha256":sha(checkpoint/"optimizer_state.pkl"),"rng_sha256":sha(checkpoint/"rng_state.pkl"),
        "dev_screen_audit_sha256":sha(OUT/"CANDIDATE_SCREEN_AUDIT.json"),
        "dev_screen_seed_base":2430000,"formal_confirmation_seed_base":2500000,
        "formal_confirmation": {"episodes_per_stage":128,"stages":[0,1],"stage0_seed_range":[2500000,2500127],"stage1_seed_range":[2501000,2501127],"min_captures":minimum_captures(128),"max_collisions":maximum_collisions(128)},
        "candidate_selection_locked_before_confirmation":True,"final_holdout_used":False,
        "stage_gate_status":"PENDING_NEW_128_EPISODE_CONFIRMATION","selected_for_real_robot_motion":False}
    lockfile=OUT/"CANDIDATE_LOCK.json"
    if lockfile.exists():
        raise FileExistsError(lockfile)
    lockfile.write_text(json.dumps(result,indent=2,ensure_ascii=False),encoding="utf-8")
    state_path=ROOT/"PROJECT_STATE.json"
    state=json.loads(state_path.read_text(encoding="utf-8"))
    state["current_status"]="candidate locked; independent L0/L1 confirmation running"
    state["training"]["next_action"]="128-episode independent confirmation of L0 and L1, including prior-skill retention"
    state["candidate_lock"]={"path":str(lockfile),"candidate":name,"model_sha256":result["model_sha256"],"vecnormalize_sha256":result["vecnormalize_sha256"]}
    state_path.write_text(json.dumps(state,indent=2,ensure_ascii=False),encoding="utf-8")
    print(json.dumps(result,indent=2,ensure_ascii=False))


if __name__=="__main__":main()
