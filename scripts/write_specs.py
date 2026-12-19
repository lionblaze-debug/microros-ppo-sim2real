"""Write machine-readable contracts for simulation and offline consumers."""
import json

from deployment.observation_adapter import HIGH, LOW
from envs.config import ROOT, load_config


def main():
    names = [f"scan_sector_{i:02d}" for i in range(24)]
    names += ["dx", "dy", "dvx", "dvy", "visible", "age", "v", "omega", "last_v_cmd", "last_omega_cmd"]
    units = ["m"]*26 + ["m/s", "m/s", "bool", "s", "m/s", "rad/s", "m/s", "rad/s"]
    source = ["LaserScan"]*24 + ["camera + LaserScan + odom/imu"]*6 + ["odom_raw", "imu", "cmd_vel", "cmd_vel"]
    invalid = ["12 m if no valid return"]*24 + ["finite coasting then 0"]*4 + ["0 on failure", "cap at 0.55 s"]
    invalid += ["hold delayed value in sim, watchdog during deployment"]*2 + ["0 at reset"]*2
    features = [dict(index=i, name=name, unit=units[i], range=[float(LOW[i]),float(HIGH[i])],
                     invalid=invalid[i], source=source[i], normalization="paired VecNormalize clip_obs=10")
                for i, name in enumerate(names)]
    cfg = load_config()
    obs = dict(version=cfg["version"], shape=[34], dtype="float32", frame="base_link, x forward y left",
               sector_degrees=15, sector_origin_degrees=-180, sector_intervals="left-closed, right-open",
               features=features)
    action = dict(version=cfg["version"], shape=[2], range=[-1,1],
                  map=[dict(index=0, twist="linear.x", scale=cfg["red"]["v_max"], unit="m/s"),
                       dict(index=1, twist="angular.z", scale=cfg["red"]["omega_max"], unit="rad/s")],
                  message="geometry_msgs/msg/Twist", drive=cfg["red"],
                  saturation="uniform scale to cap both sides given v +/- ROBOT_APB*omega",
                  rate="20 Hz, held across 10 substeps")
    for name, data in [("observation_spec", obs), ("action_spec", action)]:
        (ROOT/"configs"/f"{name}.json").write_text(json.dumps(data, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
