"""Local official file inventory; firmware inputs are read-only and never executed."""
from hashlib import file_digest
import json
from pathlib import Path
import re
import tarfile
import zipfile

from envs.config import ROOT

LOCAL = Path("D:/MicroROS Robot")
OUT = ROOT/"outputs/hardware_v11"


def sha(path):
    with path.open("rb") as source:
        return file_digest(source,"sha256").hexdigest()


def main():
    files = sorted(p for p in LOCAL.rglob("*") if p.is_file())
    archives = {}
    related = re.compile(r"urdf|\.stl$|ms200|42670|/servo[_.\/]|pid_ctrl|colorHSV|colorTracker|mono_Tracker|"
                         r"car_motion|pwm_motor|/encoder[_.\/]|assembly|装配|组装|摄像头",re.I)
    candidates = [str(p.relative_to(LOCAL)) for p in files if related.search(p.as_posix())]
    for path in files:
        if path.suffix.lower()==".zip":
            with zipfile.ZipFile(path) as archive:
                names = archive.namelist()
                hit = [x for x in names if related.search(x)]
                item = dict(members=len(names),matched=hit,sha256=sha(path))
                if path.name=="yahboomcar_ws.zip":
                    frozen = ROOT/"assets/official"
                    root = "yahboomcar_ws/src/yahboomcar_description"
                    model = root+"/urdf/MicroROS.urdf"
                    import hashlib
                    artifacts = [model]+[x for x in names if x.startswith(root+"/meshes/")
                                                   and (frozen/x).is_file()]
                    item["frozen_model_matches"] = {
                        x:hashlib.sha256(archive.read(x)).hexdigest()==sha(frozen/x) for x in artifacts}
                    assert len(artifacts)==10 and all(item["frozen_model_matches"].values())
                archives[str(path.relative_to(LOCAL))] = item
        elif path.name.endswith(".tar.gz"):
            with tarfile.open(path) as archive:
                names = archive.getnames()
                archives[str(path.relative_to(LOCAL))] = dict(members=len(names),
                       matched=[x for x in names if related.search(x)],sha256=sha(path))
    evidence = {}
    for path in files:
        p = path.as_posix()
        if (path.name in {"motor.c","motor.h","car_motion.c","car_motion.h","pwm_motor.c","pwm_motor.h",
                          "encoder.c","encoder.h","ms200.c","ms200.h","servo.c","servo.h","icm42670p.c"}
            and any(x in p for x in ("/car_motion/","/servo_subscriber/","/read_lidar/","/imu_publisher/"))
            or path.name=="main.c" and any(x in p for x in ("/servo_subscriber/","/lidar_publisher/",
                        "/imu_publisher/","/odom_publisher/","/twist_subscriber/"))
            or path.suffix.lower()==".pdf" and any(x in path.name for x in
                   ("MS200k","MS200e","ICM-42670","310电机","组装教程"))
            or path.suffix.lower()==".md" and "5.ROS-WiFi" in p):
            evidence[p] = sha(path)
    OUT.mkdir(parents=True,exist_ok=True)
    report = dict(source_root=str(LOCAL),file_count=len(files), related_paths=candidates,
                  archives=archives,reviewed_evidence_sha256=evidence)
    (OUT/"official_inventory.json").write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf-8")
    print(f"{len(files)} files, {len(archives)} archives, {len(evidence)} targeted source records")


if __name__ == "__main__":
    main()
