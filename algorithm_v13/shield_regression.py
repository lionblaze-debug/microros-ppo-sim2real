"""Verify measured stopping coverage and sensor-only command limiting."""
import json

import numpy as np

from algorithm_v12.diagnose import freeze, save
from algorithm_v13.calibrate import OUT
from algorithm_v13.shield import angular_stop, limit, linear_stop
from sensors.lidar import Scan


def fixture(overrides):
    angles=np.linspace(-np.pi,np.pi,360,endpoint=False)
    ranges=np.full(360,2.)
    for angle,distance in overrides:
        ranges[np.argmin(abs(angles-angle))]=distance
    return Scan(.1,np.zeros(2),angles,ranges,np.zeros(3),12.)


def main():
    data=json.loads((OUT/"braking.json").read_text(encoding="utf-8"))
    for row in data["episodes"]:
        if row["axis"]=="translation":
            assert linear_stop(row["initial_speed"])>=row["displacement_m"]
        else:
            assert angular_stop(row["initial_speed"])>=row["sweep_rad"]
    results={}
    cases={
        "clear":([.4,.5],[0.,0.],[],.06,"clear"),
        "front":([.4,0.],[0.,0.],[(0,.19)],.06,"swept_footprint_limit"),
        "rear":([-.4,0.],[0.,0.],[(-np.pi,.19)],.06,"swept_footprint_limit"),
        "drift":([.1,0.],[.4,0.],[(0,.17)],.06,"braking_sweep_risk"),
        "stale":([.4,.5],[0.,0.],[],.30,"stale_or_missing_scan_odom"),
    }
    for name,(command,measured,points,age,expected) in cases.items():
        decision=limit(command,measured,fixture(points),age,.05)
        assert decision.reason==expected,(name,decision)
        assert np.all(abs(decision.safe)<=abs(decision.raw))
        assert np.all(decision.safe*decision.raw>=0)
        results[name]=dict(reason=decision.reason,raw=decision.raw.tolist(),safe=decision.safe.tolist())
    save(OUT/"shield_regression.json",dict(status="PASS",braking_fixtures=len(data["episodes"]),
         tests=results,hardware_lock_sha256=freeze()))


if __name__=="__main__":
    main()
