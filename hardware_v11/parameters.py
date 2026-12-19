import json
from pathlib import Path

from hardware_v11.model import PACKAGE,TIMING
from hardware_v11.sources import LOCAL

ROOT_SOURCE = LOCAL/"18.程序源码汇总/microROS_Robot-SRC"
SAMPLES = ROOT_SOURCE/"Samples"
ESP = SAMPLES/"esp32_samples"
MICRO = SAMPLES/"microros_samples"
WIFI = next(ROOT_SOURCE.rglob("yahboomcar_ws.zip"))
URDF = f"{WIFI}!/yahboomcar_ws/src/yahboomcar_description/urdf/MicroROS.urdf"
MS200K = next(LOCAL.rglob("*MS200k*.pdf"))
MS200E = next(LOCAL.rglob("*MS200e*.pdf"))
MOTOR = ESP/"car_motion/components/motor"
PWM = ESP/"car_motion/components/pwm_motor"
SERVO = MICRO/"servo_subscriber/components/servo/servo.h"
VISION = f"{WIFI}!/yahboomcar_ws/src/yahboom_esp32ai_car/yahboom_esp32ai_car"
ASSEMBLY = LOCAL/"2.组装教程/组装教程.pdf"


def entry(official,original,new,units,source,location,category,calibrate,notes=""):
    return dict(official=official,original_sim=original,new_sim=new,units=units,source=str(source),
                locator=location,category=category,needs_hardware_calibration=calibrate,notes=notes)


def main():
    c = TIMING
    rows = {
      "CAD envelope":entry(None,[199.6,153,124.2],[199.6,153,124.2],"mm",URDF,"links and STL bounds",
         "DERIVED",True,"Neutral geometry, not assembled measurements"),
      "CAD mass sum":entry(None,.35548,.35548,"kg",URDF,"inertials on 9 links","DERIVED",True,
         "Weigh secured robot with battery; identify COM and inertia"),
      "tire diameter":entry(None,48,48,"mm",MOTOR/"motor.h","line 16 and STL bounds","DERIVED",True),
      "geometric track/wheelbase":entry(None,[135,95],[135,95],"mm",URDF,"four wheel joint origins, lines 84–257","DERIVED",True),
      "wheel rotation axes":entry([[0,1,0],[0,-1,0]],"per URDF","unchanged","unit axis",URDF,"lines 97,150,203,256","OFFICIAL_SOURCE",False),
      "ROBOT_APB":entry(.115,.115,.115,"m",ESP/"car_motion/components/car_motion/car_motion.h","line 17","OFFICIAL_SOURCE",True,
         "Kinematic half coefficient, not half of geometric track"),
      "encoder":entry(1040,1040,1040,"counts/output rev",MOTOR/"motor.h","line 14","OFFICIAL_SOURCE",True,
         "310 motor PDF p3: Hall 13 ppr ×20 reduction ×4 quadrature"),
      "drive firmware wheel speed clamp":entry(1.,.576,.576,"m/s",MOTOR/"motor.h","line 20","OFFICIAL_SOURCE",True,
         "Inherited simulation wheel limit .024 m ×24 rad/s; no extrapolation to loaded vehicle"),
      "drive stroke":entry(None,[.48,3.0],[.48,3.0],"m/s,rad/s",MOTOR/"motor.h","line 20, individual motor clamp only","ASSUMED",True),
      "wheel PID":entry([1.,.2,.2],"MuJoCo velocity servo",[1.,.2,.2],"PWM ticks/count domain",MOTOR/"motor.c","lines 55–93","OFFICIAL_SOURCE",True),
      "wheel PID and encoder refresh":entry(100,"velocity servo at 200 Hz",100,"Hz",MOTOR/"motor.h","lines 14–20","OFFICIAL_SOURCE",True),
      "PWM base, dead compensation, duty limit":entry([25000,200,400],None,[25000,200,400],"Hz,ticks,ticks",PWM/"pwm_motor.h",
         "lines 27–43","OFFICIAL_SOURCE",True,"PWM is averaged in simulator"),
      "virtual motor plant":entry(None,"velocity actuator",c["motor"],"mixed",MOTOR/"motor.c","lines 67–71 stop at PWM","ASSUMED",True),
      "gimbal joints":entry("jq1, jq2","fixed","two position actuators","axis",URDF,"lines 405–474","OFFICIAL_SOURCE",True),
      "servo topic and message":entry(["servo_s1","servo_s2","Int32"],None,"same offline contract","ROS2",
         MICRO/"servo_subscriber/main/main.c","lines 57–72,123–132","OFFICIAL_SOURCE",True),
      "servo PWM and limits":entry([50,500,2500,[-90,90],[-90,20]],None,[50,500,2500,[-90,90],[-90,20]],
         "Hz,µs,µs,deg,deg",SERVO,"lines 14–33","OFFICIAL_SOURCE",True),
      "servo neutral assembly and response":entry([0,-60],"fixed",c["servo"],"mixed",SERVO,
         "lines 27–33 give commands at startup","ASSUMED",True,
         "Release neutral transform, sign and safe hard travel are independent from command limits"),
      "camera transport":entry("CompressedImage /espRos/esp32camera",None,"simulated delayed RGB/HSV path","ROS2",
         VISION+"/mono_Tracker.py","lines 19–20,60–76,161–182","OFFICIAL_SOURCE",True,
         "640×480 center in tracker is an algorithm assumption, not stream calibration"),
      "camera acquisition, geometry and latency":entry(None,[20,78,55],c["camera"],"Hz,deg,px,seconds",
         VISION+"/mono_Tracker.py","lines 76,163 only","ASSUMED",True,
         "Sensor part number, actual FPS, distortion and processing delays not verified"),
      "laser device":entry("MS200k, dToF single-line","generic MS200","MS200k configuration","model",MS200K,"p5",
         "OFFICIAL_NOMINAL",True,f"MS200e A0 also exists locally: {MS200E}; fitted suffix remains a label check"),
      "laser angle and timing":entry([360,4500,[7,15],10,.8],[360,450,10,"instant per frame"],
         [360,4500,[7,15],10,.8],"deg,points/s,Hz,Hz,deg at 10 Hz",MS200K,"p5, pp9–10","OFFICIAL_NOMINAL",True),
      "laser range, accuracy and precision":entry([[.03,12],[.01,.02],[.02,.03],[.002,.010],[.005,.015]],
         "0.03–12 m; sigma .01","1 mm output, sigma 0.002/0.010, explicit zero initial bias","m",MS200K,
         "p5, p10","OFFICIAL_NOMINAL",True,"Accuracy band and 1σ precision kept separate; 90% reflectance spec"),
      "laser elevation, zero and wavelength":entry([[.5,2],[-2,2],[895,915]],[0,0,None],[1.25,0,"not modeled"],
         "degrees, degrees, nm",MS200K,"p5","OFFICIAL_NOMINAL",True,"Elevation midpoint and zero choice are assumptions"),
      "laser emitter height":entry(None,.12418,.12418,"m nominal at rest",URDF,"radar_Joint line 356 and CAD STL",
         "DERIVED",True,"URDF top reference used as estimated optical center; offsets configurable"),
      "laser ROS sample":entry("360 bins, [-180,+180], .12–8, 90ms","fast instantaneous scan","explicit offline legacy adapter",
         "deg,m,ms",MICRO/"lidar_publisher/main/main.c","lines 63–143,182–188,239–250","OFFICIAL_SOURCE",True),
      "IMU acquisition and ranges":entry(["ICM-42670-P",400,4,2000],"gyro+encoder 40 Hz",
         ["ICM-42670-P",400,4,2000],"Hz,g,deg/s",MICRO/"imu_publisher/components/icm42670p/icm42670p.c",
         "lines 215–220,276–281,369","OFFICIAL_SOURCE",True),
      "IMU/odom publication":entry([20,20],"40 Hz combined",[20,20],"Hz",MICRO,
         "imu_publisher/main/main.c:223; odom_publisher/main/main.c:291","OFFICIAL_SOURCE",True),
      "policy rate and physics dt":entry(None,[20,.005],[20,.002],"Hz,s",URDF,"simulation-only","ASSUMED",False),
      "assembly and blue car":entry(None,"original target","original target","mixed",ASSEMBLY,"p1–3, blue is separate","TO_MEASURE",True)
    }
    (PACKAGE/"configs/hardware_parameters.yaml").write_text(json.dumps(rows,ensure_ascii=False,indent=2),
                                                           encoding="utf-8")


if __name__ == "__main__":
    main()
