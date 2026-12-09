# RCMR Adaptive Autonomy Stack

[![CI](https://github.com/<github-user>/rcmr-adaptive-autonomy-stack/actions/workflows/ci.yml/badge.svg)](https://github.com/<github-user>/rcmr-adaptive-autonomy-stack/actions/workflows/ci.yml)
![ROS 1 Melodic](https://img.shields.io/badge/ROS%201-Melodic-22314E?logo=ros)
![ROS 2](https://img.shields.io/badge/ROS%202-rclpy-22314E?logo=ros)
![Jetson Nano](https://img.shields.io/badge/NVIDIA-Jetson%20Nano-76B900?logo=nvidia)
![TensorRT](https://img.shields.io/badge/TensorRT-YOLOv4-76B900?logo=nvidia)
![PyTorch](https://img.shields.io/badge/PyTorch-Neural%20ODE-EE4C2C?logo=pytorch)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

Edge autonomy for the **Resource-Constrained Mobile Robot (RCMR) platform**: a differential-drive
robot on an NVIDIA Jetson Nano with a CSI camera, a 2-D lidar, an IMU and wheel encoders.
The stack runs the full loop on board: sensing, lidar SLAM, localization, navigation,
TensorRT object detection, and path tracking with a sampling MPC or a Neural-ODE (AD-NODE)
dynamics model driving an MPPI controller that adapts online.

Reinforcement learning for mobile robot navigation lives in the companion repository
[`rcmr-robot-learning`](https://github.com/<github-user>/rcmr-robot-learning).

## Highlights

- **Adaptive control**: AD-NODE learns the robot dynamics with a Neural ODE, infers a latent
  environment code from a sliding history window, and fine-tunes the model online from an
  experience replay buffer while MPPI plans 256 rollouts per control step.
- **Sampling MPC path tracking**: records a closed raceline from odometry and tracks it with a
  10-step (1.0 s) horizon.
- **Lidar SLAM and navigation**: gmapping, Hector, Karto and Cartographer mapping; AMCL
  localization; `move_base` with the TEB local planner; EKF fusion of wheel odometry and IMU.
- **Edge perception**: YOLOv4 compiled to a TensorRT engine with a custom CUDA YOLO layer.
- **Simulation**: URDF/Xacro model with CSI and RealSense variants, Gazebo worlds and multi-robot launch.

## Architecture

```mermaid
flowchart LR
    subgraph Sensors
        CAM[CSI camera<br/>gscam, jetson_csi_cam]
        LIDAR[RPLIDAR<br/>rplidar_ros]
        BASE[Wheel encoders and IMU<br/>rcmr_pro]
    end
    subgraph Perception
        YOLO[YOLOv4 TensorRT<br/>object_detection]
        EKF[Odometry EKF<br/>robot_pose_ekf]
    end
    subgraph Mapping and localization
        SLAM[gmapping / Hector / Karto / Cartographer<br/>rcmr_slam, rcmr_pro]
        AMCL[AMCL]
    end
    subgraph Planning and control
        NAV[move_base + TEB<br/>rcmr_nav]
        MPC[Sampling MPC<br/>rcmr_path_recorder]
        ADNODE[AD-NODE + MPPI<br/>adnode_ros2, ROS 2]
    end
    CAM --> YOLO
    BASE --> EKF
    LIDAR --> SLAM
    EKF --> SLAM
    LIDAR --> AMCL
    SLAM --> NAV
    AMCL --> NAV
    EKF --> MPC
    EKF --> ADNODE
    NAV -->|/cmd_vel| DRIVER[Base driver<br/>rcmr_pro]
    MPC -->|/cmd_vel| DRIVER
    ADNODE -->|/cmd_vel| DRIVER
    YOLO -->|/cmd_vel| DRIVER
```

## Repository layout

| Folder | Task |
|---|---|
| [`01_jetson_setup`](01_jetson_setup) | Prepare the Jetson Nano: `jetcard` (SD card, display and Jupyter services), `rcmr` (robot Python SDK, Docker images, notebooks), `camera_tuning` (CSI camera ISP overrides) |
| [`02_ros1_robot/catkin_ws`](02_ros1_robot/catkin_ws) | ROS 1 Melodic workspace with every robot package |
| [`03_ros2_adaptive_control/ros2_ws`](03_ros2_adaptive_control/ros2_ws) | ROS 2 workspace with `adnode_ros2` |

### ROS 1 packages (`02_ros1_robot/catkin_ws/src`)

| Task | Package | Purpose |
|---|---|---|
| Robot base | `rcmr_pro` | Base driver, odometry EKF, IMU, motor PID, lidar tools, SLAM and navigation launch files, voice demos |
| Teleoperation | `drive_bot` | Joystick (`/joy`) to `/cmd_vel` |
| Sensors | `gscam`, `jetson_csi_cam` | CSI camera publishers through GStreamer |
| Sensors | `rplidar_ros` | Slamtec RPLIDAR driver |
| SLAM and mapping | `rcmr_slam` | Joystick SLAM bringup, wheel joint states (`wheel_tf.py`), map saver (`save_map.py`) |
| SLAM and mapping | `view_slam` | RViz configurations for SLAM and navigation |
| Navigation | `rcmr_nav` | Robot model plus the `rcmr_pro` navigation stack |
| Path tracking | `rcmr_path_recorder` | Record a closed raceline from `/odom` and follow it with a sampling MPC |
| Perception | `object_detection` | YOLOv4 TensorRT detector publishing annotated images and velocity commands |
| Simulation | `rcmr_world` | URDF/Xacro model, meshes and Gazebo worlds |

### Jetson notebooks (`01_jetson_setup/rcmr/notebooks`)

| Notebook | Task |
|---|---|
| `basic_motion` | Drive the motors |
| `teleoperation` | Gamepad control |
| `collision_avoidance` | Collect data, train and run a blocked/free classifier (AlexNet, ResNet-18, TensorRT) |
| `road_following` | Collect data, train and run a steering regressor (TensorRT) |
| `object_following` | Follow objects detected by SSD |

## Getting started

### Requirements

| Component | Version |
|---|---|
| Board | NVIDIA Jetson Nano, JetPack 4 (Ubuntu 18.04) |
| ROS 1 | Melodic |
| ROS 2 | Any rclpy distribution (for `adnode_ros2`) |
| Python | 3.6+ on the robot, 3.8+ for the ROS 2 trainers |
| Deep learning | PyTorch, TensorRT, PyCUDA |

### 1. Prepare the Jetson

```bash
cd 01_jetson_setup/jetcard && ./install.sh
cd ../rcmr && sudo python3 setup.py install
sudo cp ../camera_tuning/camera_overrides.isp /var/nvidia/nvcam/settings/
```

### 2. Build the ROS 1 workspace

The robot scripts expect the Linux user `rcmr` and the workspace at `~/catkin_ws`. If the robot
uses another user, create a link once: `sudo ln -s /home/<user> /home/rcmr`.

```bash
ln -s "$PWD/02_ros1_robot/catkin_ws" ~/catkin_ws
cd ~/catkin_ws && rosdep install --from-paths src --ignore-src -y
catkin_make && source devel/setup.bash
```

Object detection needs two device-specific files that are not stored in Git:

1. `src/object_detection/src/plugins/libyolo_layer.so`: run `make` in that folder.
2. `src/object_detection/src/yolov4.trt`: build a YOLOv4 TensorRT engine on the Jetson and place it there.

### 3. Run

```bash
roslaunch rcmr_slam rcmr_slam.launch                  # drive with a joystick and build a map
rostopic pub -1 /save_map_cmd std_msgs/Bool true      # save the map
roslaunch rcmr_nav rcmr_nav.launch                    # navigate on the saved map
rosrun rcmr_path_recorder path_recorder.py            # record a raceline
rosrun rcmr_path_recorder mpc_controller.py           # track it with the sampling MPC
roslaunch object_detection obj_detection.launch       # YOLOv4 TensorRT detection
roslaunch rcmr_world rcmr_world.launch                # Gazebo simulation
```

### 4. Adaptive control on ROS 2

```bash
cd 03_ros2_adaptive_control/ros2_ws
colcon build --packages-select adnode_ros2 && source install/setup.bash
ros2 launch adnode_ros2 adnode.launch.py reference_csv:=<path>/raceline.csv
```

Training (Phase 1 with privileged information, Phase 2 adaptive module) is described in
[`adnode_ros2/README.md`](03_ros2_adaptive_control/ros2_ws/src/adnode_ros2/README.md).

## Third-party code

These folders come from other projects and keep their original licenses:

| Folder | Source | License |
|---|---|---|
| `01_jetson_setup/rcmr` | [NVIDIA-AI-IOT upstream](https://github.com/NVIDIA-AI-IOT/jetbot) | MIT |
| `01_jetson_setup/jetcard` | [NVIDIA-AI-IOT upstream](https://github.com/NVIDIA-AI-IOT/jetcard) | MIT |
| `02_ros1_robot/catkin_ws/src/rcmr_pro` | [Waveshare upstream](https://github.com/waveshare/jetbot_pro) | Not stated upstream |
| `02_ros1_robot/catkin_ws/src/gscam` | [ros-drivers/gscam](https://github.com/ros-drivers/gscam) | BSD |
| `02_ros1_robot/catkin_ws/src/jetson_csi_cam` | [peter-moran/jetson_csi_cam](https://github.com/peter-moran/jetson_csi_cam) | MIT |
| `02_ros1_robot/catkin_ws/src/rplidar_ros` | [Slamtec/rplidar_ros](https://github.com/Slamtec/rplidar_ros) | BSD |
| `02_ros1_robot/catkin_ws/src/rcmr_world` | [ICONgroupCWC upstream](https://github.com/ICONgroupCWC/jetbot_world) | MIT |
| `02_ros1_robot/catkin_ws/src/object_detection/src/plugins` | [jkjung-avt/tensorrt_demos](https://github.com/jkjung-avt/tensorrt_demos) | MIT |

AD-NODE follows Tsao et al., *AD-NODE: Adaptive Dynamics Learning with Neural ODEs for Mobile
Robots Control*, arXiv:2510.05443.

## Citation

If you use this work, cite it with the metadata in [`CITATION.cff`](CITATION.cff)
(GitHub shows a "Cite this repository" button).

## License

Original code in this repository is released under the [MIT License](LICENSE).
Third-party folders keep their own licenses.
