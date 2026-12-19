cmake_minimum_required(VERSION 3.8)
project(microros_ppo_gz_plugins)

if(NOT CMAKE_CXX_STANDARD)
  set(CMAKE_CXX_STANDARD 17)
endif()
if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

find_package(ament_cmake REQUIRED)
find_package(gazebo_dev REQUIRED)
find_package(gazebo_ros REQUIRED)
find_package(rclcpp REQUIRED)
find_package(std_msgs REQUIRED)

# same pattern as gazebo_plugins/CMakeLists.txt in gazebo_ros_pkgs (Humble)
link_directories(${gazebo_dev_LIBRARY_DIRS})

add_library(microros_ppo_gz_joint_velocity SHARED
  src/joint_velocity_command.cpp
)
ament_target_dependencies(microros_ppo_gz_joint_velocity
  "gazebo_dev"
  "gazebo_ros"
  "rclcpp"
  "std_msgs"
)

install(TARGETS microros_ppo_gz_joint_velocity
  LIBRARY DESTINATION lib
  ARCHIVE DESTINATION lib
  RUNTIME DESTINATION bin
)

ament_export_libraries(microros_ppo_gz_joint_velocity)
ament_package()
