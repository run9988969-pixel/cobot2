#!/usr/bin/env python3
"""실기(Real HW) · Virtual 브링업 위에서 구동하는 cobot2 인식·제어 앱 전용 런치 파일 (Gazebo 미포함).

`m0609_rg2_bringup/launch/bringup.launch.py`가 띄운 실기/가상 드라이버(`/dsr01/dsr_controller2/*`,
`/onrobot/*`, `/camera/*`, `/tf`)에 붙어 `cobot2_grasp_estimator`와 `cobot2_task_executor`만 정석 기동합니다.

사용 예:
  source scripts/ros_env.sh lan
  ros2 launch cobot2_control cobot2_real_app.launch.py record_bag:=true rviz_debug:=true
"""

from __future__ import annotations

import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration, PythonExpression
from launch_ros.actions import Node


def generate_launch_description() -> LaunchDescription:
    default_zones_real = os.path.join(
        get_package_share_directory("cobot2_control"), "config", "zones_real.yaml"
    )
    args = [
        DeclareLaunchArgument("environment", default_value="real", description="real | virtual"),
        DeclareLaunchArgument("namespace", default_value="/dsr01", description="Doosan controller namespace"),
        DeclareLaunchArgument("perception_mode", default_value="auto", description="auto | remote_seg | local_rgbd_pca"),
        DeclareLaunchArgument("self_filter_mode", default_value="urdf_mesh", description="urdf_mesh | z_slice"),
        DeclareLaunchArgument("floor_z_m", default_value="0.0036", description="D435i depth tabletop Z in base_link [m]"),
        DeclareLaunchArgument("zones_config", default_value=default_zones_real, description="실기 TCP 기준 작업공간/구역 YAML"),
        DeclareLaunchArgument("auto_move_lookout", default_value="false", description="실기 안전을 위해 기본 false (HMI에서 수동 클릭)"),
        DeclareLaunchArgument("enable_closed_loop_refine", default_value="true", description="2-Step Pre-grasp Look-again"),
        DeclareLaunchArgument("enable_descent_tracking", default_value="false", description="하강 중 연속 추적 보정 (실기 저속 확인 후 사용)"),
        DeclareLaunchArgument("use_compressed", default_value="true", description="실기 LAN 대역폭 보호: JPEG/PNG compressed 토픽 구독"),
        DeclareLaunchArgument("record_bag", default_value="true", description="Record MCAP episode bags into <ws>/bag/"),
        DeclareLaunchArgument("bag_profile", default_value="debug", description="debug | train"),
        DeclareLaunchArgument("start_legacy_bridge", default_value="false", description="Optional /selected_object bridge"),
        DeclareLaunchArgument("rviz_debug", default_value="false", description="Launch self-filter debug RViz2"),
        DeclareLaunchArgument("rviz_config", default_value="config/rviz/self_filter_debug.rviz", description="RViz2 config path"),
    ]

    grasp_estimator = Node(
        package="cobot2_perception",
        executable="grasp_estimator_node",
        name="cobot2_grasp_estimator",
        parameters=[{
            "perception_mode": LaunchConfiguration("perception_mode"),
            "self_filter_mode": LaunchConfiguration("self_filter_mode"),
            "floor_z_m": LaunchConfiguration("floor_z_m"),
            "use_compressed": LaunchConfiguration("use_compressed"),
        }],
        output="screen",
    )

    legacy_bridge = Node(
        package="cobot2_perception",
        executable="legacy_selected_object_bridge",
        name="legacy_selected_object_bridge",
        condition=IfCondition(LaunchConfiguration("start_legacy_bridge")),
        output="screen",
    )

    task_executor = Node(
        package="cobot2_control",
        executable="task_executor_node",
        name="cobot2_task_executor",
        parameters=[{
            "environment": LaunchConfiguration("environment"),
            "namespace": LaunchConfiguration("namespace"),
            "zones_config": LaunchConfiguration("zones_config"),
            "use_rt_topics": True,
            "virtual_assume_grasp": PythonExpression(["'", LaunchConfiguration("environment"), "' == 'virtual'"]),
            "auto_move_lookout": LaunchConfiguration("auto_move_lookout"),
            "enable_closed_loop_refine": LaunchConfiguration("enable_closed_loop_refine"),
            "enable_descent_tracking": LaunchConfiguration("enable_descent_tracking"),
            "record_bag": LaunchConfiguration("record_bag"),
            "bag_profile": LaunchConfiguration("bag_profile"),
        }],
        output="screen",
    )

    rviz_node = Node(
        package="rviz2",
        executable="rviz2",
        arguments=["-d", LaunchConfiguration("rviz_config")],
        condition=IfCondition(LaunchConfiguration("rviz_debug")),
        output="log",
    )

    return LaunchDescription([
        *args,
        grasp_estimator,
        legacy_bridge,
        task_executor,
        rviz_node,
    ])
