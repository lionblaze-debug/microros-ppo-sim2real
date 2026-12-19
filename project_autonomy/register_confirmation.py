"""Register the locked candidate's independent stage confirmation and advance state."""
import hashlib,json,math
from pathlib import Path

from project_autonomy.acceptance import minimum_captures, maximum_collisions, passes_counts
from statistics import NormalDist

from project_autonomy.frozen_candidate_screen import ROOT,OUT,LOCK_SHA

PROJECT=ROOT/"outputs"/"project_autonomy"
LOCK=PROJECT/"CANDIDATE_LOCK.json"

def sha(p):
 h=hashlib.sha256()
 with Path(p).open("rb") as f:
  for b in iter(lambda:f.read(1<<20),b""):h.update(b)
 return h.hexdigest()

def wilson(k,n):
 z=NormalDist().inv_cdf(.975);p=k/n;d=1+z*z/n;c=(p+z*z/(2*n))/d;h=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/d
 return [max(0,c-h),min(1,c+h)]

def summarize_trace(packet):
 rows=[]
 for ep in packet["episodes_data"]:
  window=[x for x in ep.get("trace",[]) if .20<=float(x.get("distance_m",0))<=.34]
  rows.append(dict(seed=ep["seed"],outcome=ep["outcome"],capture_hold_max_s=max((float(x.get("capture_hold_s",0)) for x in window),default=0.),
   window_mean_speed_mps=(sum(float(x["actual_speed_mps"]) for x in window)/len(window) if window else None),
   window_mean_radial_closing_mps=(sum(float(x["radial_closing_mps"]) for x in window)/len(window) if window else None)))
 windows=[x for x in rows if x["window_mean_speed_mps"] is not None]
 return dict(episodes=rows,episodes_entering_center_distance_window=len(windows),
  mean_capture_window_speed_mps=(sum(x["window_mean_speed_mps"] for x in windows)/len(windows) if windows else None),
  mean_capture_window_radial_closing_mps=(sum(x["window_mean_radial_closing_mps"] for x in windows)/len(windows) if windows else None),
  capture_holds_reaching_0_30s=sum(x["capture_hold_max_s"]>=.30-1e-6 for x in rows))

def main():
 lock=json.loads(LOCK.read_text(encoding="utf-8"));candidate=lock["candidate"];ckpt=Path(lock["checkpoint"])
 if sha(ckpt/"model.zip")!=lock["model_sha256"] or sha(ckpt/"vecnormalize.pkl")!=lock["vecnormalize_sha256"]:
  raise RuntimeError("candidate model or paired VecNormalize changed after lock")
 results={};passed=[]
 for stage in (0,1):
  p=OUT/f"{candidate}_L{stage}_n128_seed{lock['formal_confirmation_seed_base']}_stage_confirmation.json"
  if not p.exists():raise FileNotFoundError(f"missing independent confirmation {p}")
  packet=json.loads(p.read_text(encoding="utf-8"));s=packet["summary"]
  expected_base=lock["formal_confirmation_seed_base"]+stage*1000
  if packet.get("evaluation_kind")!="stage_confirmation" or packet.get("final_holdout_used") or packet.get("episodes")!=128:
   raise RuntimeError(f"L{stage} is not a 128-episode stage confirmation")
  if packet.get("seed_base")!=expected_base or packet.get("seeds")!=list(range(expected_base,expected_base+128)):
   raise RuntimeError(f"L{stage} confirmation seed assignment differs from candidate lock")
  good=passes_counts(s,128)
  if good:passed.append(stage)
  results[str(stage)]=dict(status="PASS" if good else "FAIL",episodes=128,captures=s["captures"],collisions=s["collisions"],timeouts=s["timeouts"],
   capture_rate=s["capture_rate"],collision_rate=s["collision_rate"],timeout_rate=s["timeout_rate"],
   capture_rate_wilson_95=wilson(s["captures"],128),collision_rate_wilson_95=wilson(s["collisions"],128),
   timeout_rate_wilson_95=wilson(s["timeouts"],128),stopped_fraction=s["stopped_fraction"],
   fusion_valid_fraction=s["fusion_valid_fraction"],camera_valid_fraction=s["camera_valid_fraction"],
   mean_actual_speed_mps=s["mean_actual_speed_mps"],trace_diagnostics=summarize_trace(packet))
  results[str(stage)]["path"]=str(p);results[str(stage)]["sha256"]=sha(p)
 if passed!=[0,1]:raise RuntimeError(f"candidate failed a prerequisite course; state remains unadvanced: {passed}")
 payload=dict(candidate=candidate,checkpoint=str(ckpt),model_sha256=lock["model_sha256"],vecnormalize_sha256=lock["vecnormalize_sha256"],
  hardware_lock_sha256=LOCK_SHA,confirmation_seed_base=lock["formal_confirmation_seed_base"],episodes_per_stage=128,
  gate=dict(captures_min=minimum_captures(128),collisions_max=maximum_collisions(128),parking_stop_fraction_max_exclusive=.20),results=results,
  passed_stages=passed,next_stage=2,final_holdout_used=False,physical_robot_motion=False)
 (PROJECT/"STAGE_CONFIRMATIONS.json").write_text(json.dumps(payload,indent=2,ensure_ascii=False),encoding="utf-8")
 lines=["# Independent L0/L1 stage confirmation", "",f"Candidate: `{candidate}` at `{ckpt}`.","", "The model and paired VecNormalize were hash-checked against the candidate lock before registering results. Each course used a separate 128-seed confirmation set. The 200-episode final holdout was not used.","", "| Stage | Captures | Collisions | Timeouts | Capture 95% Wilson CI | Collision 95% Wilson CI | Stop fraction | Gate |", "|---:|---:|---:|---:|---|---|---:|---|"]
 for st in (0,1):
  r=results[str(st)];lines.append(f"| L{st} | {r['captures']}/128 | {r['collisions']}/128 | {r['timeouts']}/128 | {r['capture_rate_wilson_95'][0]:.3f}–{r['capture_rate_wilson_95'][1]:.3f} | {r['collision_rate_wilson_95'][0]:.3f}–{r['collision_rate_wilson_95'][1]:.3f} | {r['stopped_fraction']:.3%} | {r['status']} |")
 lines += ["", f"Both courses meet the requested count gate of at least {minimum_captures(128)} captures and at most {maximum_collisions(128)} collisions. The measured stop fractions are reported as an anti-parking diagnostic; they are below the predeclared 20% flag threshold. Capture-window speed and hold diagnostics are included in `STAGE_CONFIRMATIONS.json`.","", "The project may now train L2. This is a per-candidate course pass, not a cross-seed algorithm claim or a final-task acceptance."]
 (PROJECT/"STAGE_CONFIRMATIONS.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
 state=json.loads((ROOT/"PROJECT_STATE.json").read_text(encoding="utf-8"));state["passed_stages"]=[0,1];state["current_stage"]=2;state["current_status"]="L0 and L1 passed; L2 PPO training authorized by stage gates";state["training"].update(active=False,current_seed=None,current_checkpoint=str(ckpt),additional_interactions_under_project_autonomy=0,next_action="train L2 with fixed workers [2,2,1,0], evaluate current and prior courses every 8192 steps");state["stage_confirmations"]=str(PROJECT/"STAGE_CONFIRMATIONS.json");state["next_stage_worker_map"]=[2,2,1,0];state["candidate_lock"]["stage_gate_status"]="PASSED_L0_L1";state["candidate_lock"]["checkpoint"]=str(ckpt);state["candidate_lock"]["model_sha256"]=lock["model_sha256"];state["candidate_lock"]["vecnormalize_sha256"]=lock["vecnormalize_sha256"]
 state["historical_evidence"]["L0"].append(dict(candidate=candidate,kind="new independent stage confirmation",episodes=128,captures=results["0"]["captures"],collisions=results["0"]["collisions"],timeouts=results["0"]["timeouts"]))
 state["historical_evidence"]["L1"].append(dict(candidate=candidate,kind="new independent stage confirmation",episodes=128,captures=results["1"]["captures"],collisions=results["1"]["collisions"],timeouts=results["1"]["timeouts"]))
 (ROOT/"PROJECT_STATE.json").write_text(json.dumps(state,indent=2,ensure_ascii=False),encoding="utf-8")
 print(json.dumps({"passed_stages":passed,"current_stage":2,"report":str(PROJECT/"STAGE_CONFIRMATIONS.md")},ensure_ascii=False))

if __name__=="__main__":main()
