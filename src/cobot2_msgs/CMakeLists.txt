cmake_minimum_required(VERSION 3.8)
project(cobot2_msgs)

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

find_package(ament_cmake REQUIRED)
find_package(rosidl_default_generators REQUIRED)
find_package(builtin_interfaces REQUIRED)
find_package(std_msgs REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(action_msgs REQUIRED)

rosidl_generate_interfaces(${PROJECT_NAME}
  "msg/GraspTarget.msg"
  "msg/TaskGoalSpec.msg"
  "msg/ArmTelemetry.msg"
  "msg/ButtonEvent.msg"
  "msg/VoiceEvent.msg"
  "msg/VoiceSentence.msg"
  "msg/VoiceStatus.msg"
  "msg/SceneObject.msg"
  "msg/SceneState.msg"
  "msg/GazeSelection.msg"
  "msg/GazeRequest.msg"
  "msg/GazeStatus.msg"
  "msg/GazeView.msg"
  "msg/GazeInput.msg"
  "msg/OrchestratorState.msg"
  "srv/EstimateGrasp.srv"
  "srv/RefineGrasp.srv"
  "srv/QueryPoint3D.srv"
  "srv/SubmitUtterance.srv"
  "action/ExecuteTask.action"
  "action/ManualMove.action"
  "action/SegmentAtPixel.action"
  "action/SegmentAll.action"
  "action/RunScan.action"
  DEPENDENCIES builtin_interfaces std_msgs geometry_msgs sensor_msgs action_msgs
)

ament_export_dependencies(rosidl_default_runtime)
ament_package()
