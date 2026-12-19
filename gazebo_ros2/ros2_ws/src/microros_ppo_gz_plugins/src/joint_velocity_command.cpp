// Per-joint wheel velocity command plugin for Gazebo Classic 11 + ROS 2 Humble.
//
// SDF usage (inside <model>):
//
//   <plugin name="wheel_velocity_controller"
//           filename="libmicroros_ppo_gz_joint_velocity.so">
//     <ros>
//       <namespace>/red</namespace>
//     </ros>
//     <max_torque>0.12</max_torque>          <!-- optional, default 0.12 N*m -->
//     <joint_name>zq</joint_name>
//     <joint_name>zh</joint_name>
//     <joint_name>yq</joint_name>
//     <joint_name>yh</joint_name>
//   </plugin>
//
// For every <joint_name> the plugin subscribes to "ctrl/<joint_name>" relative
// to its ROS namespace (here: /red/ctrl/zq ...), std_msgs/Float64, in rad/s,
// using the signed joint axis convention. At every world update the latest
// command is applied to the joint's ODE velocity motor:
//
//   joint->SetParam("fmax", 0, max_torque);   // done once in Load()
//   joint->SetParam("vel",  0, command);      // every physics step
//
// This is the Gazebo Classic equivalent of the gz-sim JointController
// (velocity mode) used by the Harmonic variant, so core.DriveModel in the
// policy node still owns the 1-tick delay, first-order lag and accel/brake
// limits, and Gazebo only has to enforce the commanded joint speed.

#include <gazebo/common/Events.hh>
#include <gazebo/common/Plugin.hh>
#include <gazebo/physics/Joint.hh>
#include <gazebo/physics/Model.hh>
#include <gazebo_ros/node.hpp>
#include <rclcpp/rclcpp.hpp>
#include <sdf/Element.hh>
#include <std_msgs/msg/float64.hpp>

#include <algorithm>
#include <cstddef>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace gazebo_plugins
{
namespace
{
constexpr double kCommandClamp = 100.0;   // rad/s, far above the 24 rad/s wheel ceiling
constexpr double kDefaultMaxTorque = 0.12;
}  // namespace

class MicrorosJointVelocity : public gazebo::ModelPlugin
{
public:
  MicrorosJointVelocity() = default;
  ~MicrorosJointVelocity() override = default;

  void Load(gazebo::physics::ModelPtr model, sdf::ElementPtr sdf) override
  {
    ros_node_ = gazebo_ros::Node::Get(sdf);
    auto logger = ros_node_->get_logger();

    if (!sdf->HasElement("joint_name")) {
      RCLCPP_ERROR(logger, "wheel velocity plugin is missing <joint_name>, cannot proceed");
      return;
    }
    if (sdf->HasElement("max_torque")) {
      max_torque_ = sdf->GetElement("max_torque")->Get<double>();
    }

    sdf::ElementPtr elem = sdf->GetElement("joint_name");
    while (elem) {
      const std::string joint_name = elem->Get<std::string>();
      gazebo::physics::JointPtr joint = model->GetJoint(joint_name);
      if (!joint) {
        RCLCPP_ERROR(logger, "Joint [%s] does not exist!", joint_name.c_str());
        return;
      }
      // Enable the ODE velocity motor: fmax is the torque budget of the motor.
      joint->SetParam("fmax", 0, max_torque_);

      const std::size_t index = joints_.size();
      joints_.push_back(joint);
      commands_.push_back(0.0);

      const std::string topic = "ctrl/" + joint_name;
      subs_.push_back(ros_node_->create_subscription<std_msgs::msg::Float64>(
        topic, 10,
        [this, index](const std_msgs::msg::Float64::SharedPtr msg) {
          const double value = std::max(-kCommandClamp, std::min(kCommandClamp, msg->data));
          std::lock_guard<std::mutex> lock(commands_mutex_);
          commands_[index] = value;
        }));
      RCLCPP_INFO(logger, "Wheel joint [%s]: velocity command on [ctrl/%s]",
                  joint_name.c_str(), joint_name.c_str());

      elem = elem->GetNextElement("joint_name");
    }

    if (joints_.empty()) {
      RCLCPP_ERROR(logger, "wheel velocity plugin found no joints");
      return;
    }

    update_connection_ = gazebo::event::Events::ConnectWorldUpdateBegin(
      std::bind(&MicrorosJointVelocity::OnUpdate, this));

    RCLCPP_INFO(logger, "Wheel velocity controller ready: %zu joints, max torque %.3f N*m",
                joints_.size(), max_torque_);
  }

private:
  void OnUpdate()
  {
    std::vector<double> commands;
    {
      std::lock_guard<std::mutex> lock(commands_mutex_);
      commands = commands_;
    }
    for (std::size_t i = 0; i < joints_.size(); ++i) {
      joints_[i]->SetParam("vel", 0, commands[i]);
    }
  }

  gazebo_ros::Node::SharedPtr ros_node_;
  std::vector<gazebo::physics::JointPtr> joints_;
  std::vector<rclcpp::Subscription<std_msgs::msg::Float64>::SharedPtr> subs_;
  std::vector<double> commands_;
  std::mutex commands_mutex_;
  gazebo::event::ConnectionPtr update_connection_;
  double max_torque_{kDefaultMaxTorque};
};

GZ_REGISTER_MODEL_PLUGIN(MicrorosJointVelocity)
}  // namespace gazebo_plugins
