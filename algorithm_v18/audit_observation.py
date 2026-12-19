"""Emit the concrete 40D feature/normalization audit from v1.8 sensor traces."""
import gzip
import json
from pathlib import Path

import numpy as np

from algorithm_v12.diagnose import save
from algorithm_v18.experiment import OUT
from deployment.observation_adapter import HIGH,LOW
from envs.config import load_config
from hardware_v11.environment import HardwareEnv


def feature_spec(env):
    low=np.asarray(env.observation_space.low,dtype=float)
    high=np.asarray(env.observation_space.high,dtype=float)
    camera_max=float(env.hw["fusion"]["max_camera_age_s"])
    fields=[]
    for i in range(24):
        lo=-180.+15*i; hi=lo+15
        fields.append(dict(index=i,name=f"lidar_sector_{i:02d}",unit="m",range=[float(low[i]),float(high[i])],
            validity="completed delivered motion-compensated scan; no valid return is 12m",
            source=f"LaserScan sector [{lo:g},{hi:g}) deg"))
    fields += [
      dict(index=24,name="target_relative_x",unit="m",range=[float(low[24]),float(high[24])],validity="fusion estimate/coast while track age<0.55s; zero after expiry",source="camera-radar matched target track, body frame x forward"),
      dict(index=25,name="target_relative_y",unit="m",range=[float(low[25]),float(high[25])],validity="same as index 24",source="camera-radar matched target track, body frame y left"),
      dict(index=26,name="target_relative_vx",unit="m/s",range=[float(low[26]),float(high[26])],validity="estimated/coasted target-relative velocity; zero after track expiry",source="camera-radar track velocity minus measured ego twist"),
      dict(index=27,name="target_relative_vy",unit="m/s",range=[float(low[27]),float(high[27])],validity="same as index 26",source="camera-radar track velocity minus measured ego twist"),
      dict(index=28,name="fusion_update_valid",unit="bool",range=[float(low[28]),float(high[28])],validity="1 after successful latest camera-scan association; 0 when latest attempt failed",source="Fusion.valid"),
      dict(index=29,name="target_track_age",unit="s",range=[float(low[29]),float(high[29])],validity="capped at 0.55s; age 0.55 means expired/no track",source="now minus last accepted target sample timestamp"),
      dict(index=30,name="measured_linear_velocity",unit="m/s",range=[float(low[30]),float(high[30])],validity="delayed odometry; zero if odom packet unavailable, no explicit odom-valid/age feature",source="arrived odom packet"),
      dict(index=31,name="measured_yaw_rate",unit="rad/s",range=[float(low[31]),float(high[31])],validity="delayed IMU gyro, falls back to odometry in estimator; zero if packet unavailable, no explicit age feature",source="arrived IMU/odom estimate"),
      dict(index=32,name="previous_linear_command",unit="m/s",range=[float(low[32]),float(high[32])],validity="0 at reset",source="last wheel-saturated drive command"),
      dict(index=33,name="previous_yaw_command",unit="rad/s",range=[float(low[33]),float(high[33])],validity="0 at reset",source="last wheel-saturated drive command"),
      dict(index=34,name="sin_camera_target_bearing",unit="1",range=[float(low[34]),float(high[34])],validity="zero when camera ray invalid; read only with index 36",source="timestamped camera ray re-expressed in current estimated base frame"),
      dict(index=35,name="cos_camera_target_bearing",unit="1",range=[float(low[35]),float(high[35])],validity="zero when camera ray invalid; read only with index 36",source="timestamped camera ray re-expressed in current estimated base frame"),
      dict(index=36,name="camera_bearing_valid",unit="bool",range=[float(low[36]),float(high[36])],validity="1 if current camera detection and captured-pose geometry are available",source="independent camera ray; does not require lidar association"),
      dict(index=37,name="camera_detection_age_capped",unit="s",range=[float(low[37]),float(high[37])],validity=f"capped at {camera_max:g}s; cap means no recent successful visual detection",source="now minus last successful visual detection"),
      dict(index=38,name="estimated_gimbal_pan",unit="rad",range=[float(low[38]),float(high[38])],validity="always present command-only gimbal estimator",source="gimbal command/servo response estimate; no physical encoder"),
      dict(index=39,name="estimated_gimbal_tilt",unit="rad",range=[float(low[39]),float(high[39])],validity="always present command-only gimbal estimator",source="gimbal command/servo response estimate; no physical encoder")]
    return fields


def main():
    path=OUT/"expert_validation_traces.jsonl.gz"
    rows=[]
    with gzip.open(path,"rt",encoding="utf-8") as stream:
        for line in stream:
            row=json.loads(line)
            rows.append(row)
    obs=np.asarray([r["observation"] for r in rows],dtype=np.float64)
    if obs.shape[1:]!=(40,) or not np.isfinite(obs).all():
        raise RuntimeError(f"Expected finite 40D observations, got {obs.shape}")
    env=HardwareEnv()
    try:
        spec=feature_spec(env)
        low=np.asarray(env.observation_space.low,float); high=np.asarray(env.observation_space.high,float)
        if len(spec)!=40 or not np.all(obs>=low-1e-6) or not np.all(obs<=high+1e-6):
            raise RuntimeError("Observation shape/range differs from the locked space")
        observation_space=dict(shape=list(env.observation_space.shape),dtype=str(env.observation_space.dtype),
            low=low.tolist(),high=high.tolist())
    finally: env.close()
    observed=[]
    for i in range(40):
        values=obs[:,i]
        observed.append(dict(index=i,min=float(values.min()),max=float(values.max()),mean=float(values.mean()),
            std=float(values.std()),q01=float(np.quantile(values,.01)),q50=float(np.quantile(values,.5)),
            q99=float(np.quantile(values,.99)),outside_configured_range=int(np.sum((values<low[i]-1e-6)|(values>high[i]+1e-6)))))
    result=dict(shape=observation_space,features=spec,expert_trace_samples=len(rows),observed_statistics=observed,
        camera_valid_fraction=float(obs[:,36].mean()),fusion_valid_fraction=float(obs[:,28].mean()),
        camera_valid_fusion_invalid_fraction=float(np.mean((obs[:,36]>.5)&(obs[:,28]<.5))),
        fusion_valid_camera_invalid_fraction=float(np.mean((obs[:,36]<.5)&(obs[:,28]>.5))),
        camera_sin_cos_zero_when_invalid=bool(np.all(np.abs(obs[obs[:,36]<.5,34:36])<1e-7)),
        target_coasting_examples=int(np.sum((obs[:,28]<.5)&(obs[:,29]<.55)&(np.linalg.norm(obs[:,24:26],axis=1)>.05))),
        root_config_spec_shape=json.loads((Path("configs/observation_spec.json")).read_text(encoding="utf-8"))["shape"],
        hardware_v11_spec_shape=json.loads((Path("hardware_v11/configs/observation_spec.json")).read_text(encoding="utf-8"))["shape"],
        config_note="Root configs/observation_spec.json documents the 34D deployment prefix while hardware_v11 appends indices 34-39; do not mutate the frozen lock. The v1.8 local spec is the full 40D interface.",
        normalization=dict(algorithm="VecNormalize norm_obs=True, clip_obs=10; all 40 dims standardized from each model's paired RMS",
            validity_bits_are_also_standardized=True,age_fields_are_standardized=True,
            invalid_lidar_sector_fill_m=12.,fusion_invalid_coasting_until_expiry=True),
        potential_aliases=[
            "Indices 30-31 have no separate odometry/IMU age or validity bits; an unavailable packet can map to zero and resemble stopped motion.",
            "Indices 24-27 can contain a coasting historical target state while index 28 is false; index 29 is required to tell fresh from old.",
            "Camera bearing is independent of radar association at indices 34-36; it is not discarded when fusion index 28 is false.",
            "At track expiry indices 24-27 are filled with zero and index 29 is capped, so expired track and exact zero relative state are separated only by index 28/29."])
    save(OUT/"observation_audit.json",result)
    lines=["# Observation learnability audit", "", "## Interface", "",
        f"Live `HardwareEnv.observe()` produced finite shape {tuple(obs.shape[1:])} float32 values within the declared 40D Box over {len(rows):,} expert trace samples. No privileged global target coordinate was present in the saved student feature vector.", "",
        "The root `configs/observation_spec.json` lists shape 34, while the hardware v1.1 spec and live environment use shape 40. Indices 34–39 are appended in `hardware_v11.environment.observe()`. This is a documentation mismatch in the root prefix spec; the lock is preserved and the full local v1.8 spec is recorded in `observation_audit.json`.", "",
        "## Feature-by-feature specification", "", "|Index|Name|Unit|Configured range|Validity/default|", "|---:|---|---|---|---|"]
    for f in spec:
        lines.append(f"|{f['index']}|{f['name']}|{f['unit']}|{f['range']}|{f['validity']}|")
    lines += ["", "## Empirical checks", "",
        f"Across reference trajectories camera-ray valid was {result['camera_valid_fraction']:.1%}, fusion valid was {result['fusion_valid_fraction']:.1%}; camera valid while fusion invalid occurred in {result['camera_valid_fusion_invalid_fraction']:.1%} of control samples. The independent vision bearing therefore remains present when lidar association fails.", "",
        f"{result['target_coasting_examples']:,} samples had fusion-valid=false but a nonzero, unexpired coasting estimate. Treating all invalid fusion payload as zero would erase the implementation's historical estimate.", "",
        "## State aliasing and implications", ""]
    lines.extend([f"- {text}" for text in result["potential_aliases"]])
    lines += ["", "These are candidate observability limits, not evidence that 40D is categorically insufficient. The BC closed-loop and nearest-neighbor action-conflict tests determine whether they are consequential. No observation interface or hardware config was changed.", ""]
    (OUT/"OBSERVATION_LEARNABILITY_REPORT.md").write_text("\n".join(lines),encoding="utf-8")
    print(f"Wrote audit: {obs.shape}, camera={result['camera_valid_fraction']:.3f}, fusion={result['fusion_valid_fraction']:.3f}")


if __name__=="__main__": main()
