#!/usr/bin/env python3
"""Copy the static L6 world and patch the red / blue spawn poses for a demo run.

    /usr/bin/python3 make_static_demo_world.py <dst> --red X Y YAW [--blue X Y YAW] [--no-state]

The red model keeps its spawn height (0.04525 m); blue stays at z=0.  Everything else
(obstacles, walls, blue_target model) is copied verbatim from pursuit_L6.world.
Unless --no-state is given, libgazebo_ros_state.so is appended (same block as the
moving world) so /gazebo/model_states feeds the referee and the video telemetry.
"""
import argparse
import os
import re

SRC = os.path.expanduser(
    "~/gazebo_ros2/ros2_ws/install/microros_ppo_gz/share/microros_ppo_gz/worlds/pursuit_L6.world")
RED_Z = 0.04525
STATE_PLUGIN = """    <plugin name="gazebo_ros_state" filename="libgazebo_ros_state.so">
      <ros>
        <namespace>/gazebo</namespace>
      </ros>
      <update_rate>40.0</update_rate>
    </plugin>
"""


def patch_pose(text: str, model_name: str, pose: str) -> str:
    pattern = re.compile(
        r"<include>\s*(?:(?!</include>).)*?<name>\s*"
        + re.escape(model_name)
        + r"\s*</name>.*?</include>",
        re.S,
    )
    matches = list(pattern.finditer(text))
    assert len(matches) == 1, f"expected exactly one include of {model_name}, got {len(matches)}"
    match = matches[0]
    block = match.group(0)
    new_block, count = re.subn(r"<pose>[^<]*</pose>", f"<pose>{pose}</pose>", block, count=1)
    assert count == 1, f"no <pose> in {model_name} include"
    return text[: match.start()] + new_block + text[match.end():]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dst")
    parser.add_argument("--src", default=SRC)
    parser.add_argument("--red", nargs=3, type=float, metavar=("X", "Y", "YAW"), required=True)
    parser.add_argument("--blue", nargs=3, type=float, metavar=("X", "Y", "YAW"), default=None)
    parser.add_argument("--no-state", action="store_true", help="do not append libgazebo_ros_state.so")
    args = parser.parse_args()

    text = open(args.src, encoding="utf-8").read()
    rx, ry, ryaw = args.red
    text = patch_pose(text, "microros_red", f"{rx:.5f} {ry:.5f} {RED_Z} 0 0 {ryaw:.6f}")
    if args.blue is not None:
        bx, by, byaw = args.blue
        text = patch_pose(text, "blue_target", f"{bx:.5f} {by:.5f} 0 0 0 {byaw:.6f}")
    if not args.no_state and "gazebo_ros_state" not in text:
        assert text.count("  </world>") == 1, "world close tag not found exactly once"
        text = text.replace("  </world>", STATE_PLUGIN + "  </world>")
    assert text.count("<include>") >= 2 and "</world>" in text
    with open(args.dst, "w", encoding="utf-8") as handle:
        handle.write(text)
    print("wrote", args.dst, "red", args.red, "blue", args.blue)


if __name__ == "__main__":
    main()
