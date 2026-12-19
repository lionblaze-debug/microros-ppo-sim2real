#!/bin/bash
# Capture key scene frames (overhead + onboard camera) during a closed-loop run.
# Run inside the Ubuntu VM (ROS 2 Humble + Gazebo Classic 11, gazebo_ros installed).
#   bash docs/tools/run_shot.sh
# Output: $HOME/diag/shot/frames/*.png + *.json.
set -u
TOOLS="$(cd "$(dirname "$0")" && pwd)"
FRAMES="$HOME/diag/shot/frames"
source /opt/ros/humble/setup.bash
source "$HOME/gazebo_ros2/ros2_ws/install/setup.bash"
pkill -f "gzserver" 2>/dev/null; pkill -f "policy_node" 2>/dev/null; pkill -f "gzclient" 2>/dev/null
sleep 1
rm -rf "$FRAMES"
mkdir -p "$FRAMES"
python3 "$TOOLS/make_shot_world.py"
DISPLAY="${DISPLAY:-:0}" LIBGL_ALWAYS_SOFTWARE=1 ros2 launch microros_ppo_gz pursuit.launch.py \
  world:=/tmp/pursuit_shot.world auto_reset:=true max_episodes:=3 headless:=true \
  > "$HOME/diag/shot/run.log" 2>&1 &
LPID=$!
python3 "$TOOLS/shot_probe.py" "$FRAMES" 2 80 > "$HOME/diag/shot/probe.log" 2>&1
kill -INT "$LPID" 2>/dev/null
sleep 2
pkill -f "gzserver" 2>/dev/null; pkill -f "policy_node" 2>/dev/null; pkill -f "gzclient" 2>/dev/null
cat "$HOME/diag/shot/probe.log"
ls -la "$FRAMES"
