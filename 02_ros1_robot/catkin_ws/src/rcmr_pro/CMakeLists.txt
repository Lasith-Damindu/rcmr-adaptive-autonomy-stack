cmake_minimum_required(VERSION 3.0.2)
project(rcmr_pro)

find_package(catkin REQUIRED COMPONENTS
  dynamic_reconfigure
  geometry_msgs
  nav_msgs
  roscpp
  rospy
  sensor_msgs
  std_msgs
  tf
)

generate_dynamic_reconfigure_options(
  cfg/pid.cfg
  cfg/CalibrateLinear.cfg
  cfg/CalibrateAngular.cfg
  cfg/laserFilter.cfg
  cfg/laserAvoidance.cfg
  cfg/laserWarning.cfg
  cfg/laserTracking.cfg
)

catkin_package(
)

include_directories(
  ${catkin_INCLUDE_DIRS}
)

add_executable(rcmr src/rcmr.cpp)
target_link_libraries(rcmr ${catkin_LIBRARIES})
