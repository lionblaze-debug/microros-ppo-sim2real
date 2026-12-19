"""Check that viewer sampling uses saved lidar points without changing simulation results."""
import copy
import json

import numpy as np

from hardware_v11.environment import HardwareEnv
from hardware_v11.model import TIMING
from hardware_v11.viewer_playback import DisplayEnv, LaserDisplay
from hardware_v11.verify import OUT


def verify():
    baseline = HardwareEnv()
    display = DisplayEnv()
    rng = np.random.default_rng(5841)
    steps = 0
    try:
        for seed in (9231,9232,9233):
            a, _ = baseline.reset(seed=seed)
            b, _ = display.reset(seed=seed)
            np.testing.assert_array_equal(a,b)
            lidar = LaserDisplay()
            lidar.update(display)
            display.on_display_sample = lidar.update
            for _ in range(45):
                action = rng.uniform(-1,1,2)
                a, ar, ad, at, _ = baseline.step(action)
                b, br, bd, bt, _ = display.step(action)
                np.testing.assert_array_equal(a,b)
                np.testing.assert_array_equal(baseline.data.qpos, display.data.qpos)
                assert (ar,ad,at)==(br,bd,bt)
                steps += 1
                if ad or at:
                    break
    finally:
        baseline.close()
        display.close()

    config = copy.deepcopy(TIMING)
    config["lidar"]["point_drop"] = 0
    display = DisplayEnv(timing=config, level=1, gimbal="fixed", solo=True)
    try:
        display.reset(seed=23)
        lidar = LaserDisplay()
        phases = []
        def samples(env):
            lidar.update(env)
            latest = env.rotating.parts[-1][-1]
            np.testing.assert_allclose(lidar.phase, latest[2], atol=1e-12)
            if np.isfinite(latest[3]):
                np.testing.assert_allclose(np.linalg.norm(lidar.endpoint-lidar.origin), latest[3], atol=1e-12)
            else:
                assert lidar.endpoint is None
            if env.rotating.last_raw is not None:
                assert len(lidar.last)==np.isfinite(env.rotating.last_raw.ranges).sum()
            assert len(lidar.current)==sum(np.isfinite(part[:,3]).sum() for part in env.rotating.parts)
            phases.append(lidar.phase)
        samples(display)
        display.on_display_sample = samples
        for _ in range(4):
            display.step(np.zeros(2))
        assert len(phases)==101
        np.testing.assert_allclose(np.diff(np.unwrap(phases)), -np.radians(7.2), atol=1e-12)
        assert lidar.turn==2 and lidar.total==901
        assert lidar.count==1
        display.hw["lidar"]["point_drop"] = 1.
        display.reset(seed=23)
        lidar = LaserDisplay()
        lidar.update(display)
        assert lidar.endpoint is None and not lidar.current
    finally:
        display.close()
    result=dict(status="PASS",parity_control_steps=steps,verified_physics_substeps=101,
                complete_scan_turns=2,phase_increment_deg=7.2,simulation_state_unchanged=True)
    folder=OUT/"acceptance"
    folder.mkdir(parents=True,exist_ok=True)
    (folder/"viewer_regression.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
    print(json.dumps(result))


if __name__=="__main__":
    verify()
