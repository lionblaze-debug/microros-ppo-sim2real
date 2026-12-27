#!/usr/bin/env python3
"""Create a copy of the Stage-2 moving-target world with an overhead camera added.

    /usr/bin/python3 make_video_world.py [src] [dst]

Default src = installed share/microros_ppo_gz/worlds/pursuit_L6_moving.world
Default dst = /tmp/pursuit_s2_video.world  (camera publishes /shot/image)
"""
import os
import sys

SRC = os.path.expanduser("~/gazebo_ros2/ros2_ws/install/microros_ppo_gz/share/microros_ppo_gz/worlds/pursuit_L6_moving.world")
DST = "/tmp/pursuit_s2_video.world"

MODEL = """    <model name="overhead_cam">
      <static>true</static>
      <pose>0 0 6.4 0 1.5707963 0</pose>
      <link name="link">
        <sensor name="overhead" type="camera">
          <always_on>true</always_on>
          <visualize>false</visualize>
          <update_rate>6</update_rate>
          <camera name="overhead">
            <horizontal_fov>0.95</horizontal_fov>
            <image>
              <width>640</width>
              <height>640</height>
              <format>R8G8B8</format>
            </image>
            <clip>
              <near>0.1</near>
              <far>30</far>
            </clip>
          </camera>
          <plugin name="overhead_ros" filename="libgazebo_ros_camera.so">
            <ros>
              <namespace>/shot</namespace>
              <remapping>overhead/image_raw:=image</remapping>
              <remapping>overhead/camera_info:=camera_info</remapping>
            </ros>
            <camera_name>overhead</camera_name>
            <frame_name>overhead_link</frame_name>
          </plugin>
        </sensor>
      </link>
    </model>
"""


def main() -> None:
    src = sys.argv[1] if len(sys.argv) > 1 else SRC
    dst = sys.argv[2] if len(sys.argv) > 2 else DST
    text = open(src, encoding="utf-8").read()
    assert "overhead_cam" not in text
    assert text.count("</world>") == 1
    out = text.replace("  </world>", MODEL + "  </world>")
    open(dst, "w", encoding="utf-8").write(out)
    print("wrote", dst, len(out))


if __name__ == "__main__":
    main()
