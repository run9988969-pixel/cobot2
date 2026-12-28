cmake_minimum_required(VERSION 3.8)
project(voice_command_msgs)

find_package(ament_cmake REQUIRED)
find_package(builtin_interfaces REQUIRED)
find_package(rosidl_default_generators REQUIRED)

# 이 폴더 이름이 msg 라서 한 단계 위를 기준으로 msg/*.msg 를 찾는다.
get_filename_component(PARENT_DIR "${CMAKE_CURRENT_SOURCE_DIR}" DIRECTORY)
rosidl_generate_interfaces(${PROJECT_NAME}
  "${PARENT_DIR}:msg/VoiceCommand.msg"
  "${PARENT_DIR}:msg/VoiceThis.msg"
  DEPENDENCIES builtin_interfaces
)

ament_export_dependencies(rosidl_default_runtime)
ament_package()
