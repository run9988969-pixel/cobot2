#!/usr/bin/env python3
"""Canonical ROS 2 Gazebo Harmonic launch for cobot2 (zero ExecuteProcess, event-driven startup).

Usage:
  source scripts/ros_env.sh local
  ros2 launch cobot2_sim cobot2_gazebo.launch.py
  ros2 launch cobot2_sim cobot2_gazebo.launch.py headless:=true rviz:=false
"""

from __future__ import annotations

import os
from pathlib import Path

from ament_index_python.packages import get_package_prefix, get_package_share_directory
from launch import LaunchDescription
from launch.actions import (
    DeclareLaunchArgument,
    IncludeLaunchDescription,
    RegisterEventHandler,
    SetEnvironmentVariable,
    TimerAction,
)
from launch.conditions import IfCondition
from launch.event_handlers import OnProcessExit
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import (
    Command,
    FindExecutable,
    LaunchConfiguration,
    PathJoinSubstitution,
    PythonExpression,
)
from launch_ros.actions import ComposableNodeContainer, Node
from launch_ros.descriptions import ComposableNode
from launch_ros.parameter_descriptions import ParameterValue
from launch_ros.substitutions import FindPackageShare


def _build_gz_resource_path() -> str:
    roots = []
    for pkg in (
        "dsr_description2",
        "m0609_rg2_bringup",
        "onrobot_rg_description",
        "realsense2_description",
        "cobot2_sim",
    ):
        try:
            parent = str(Path(get_package_share_directory(pkg)).parent)
            if parent not in roots:
                roots.append(parent)
        except Exception:
            pass
    try:
        models_dir = str(Path(get_package_share_directory("cobot2_sim")) / "models")
        if models_dir not in roots:
            roots.append(models_dir)
    except Exception:
        pass
    existing = os.environ.get("GZ_SIM_RESOURCE_PATH", "")
    if existing:
        roots.append(existing)
    return ":".join(roots)


def generate_launch_description() -> LaunchDescription:
    sim_share = Path(get_package_share_directory("cobot2_sim"))
    worlds_dir = sim_share / "worlds"
    scene_map = {
        "assistive": str(worlds_dir / "cobot2_assistive_room.sdf"),
        "tabletop": str(worlds_dir / "cobot2_tabletop.sdf"),
        "real_scan": str(worlds_dir / "cobot2_real_scan_conservative.sdf"),
        "tools": str(worlds_dir / "cobot2_scene_tools.sdf"),
        "fruits": str(worlds_dir / "cobot2_scene_fruits.sdf"),
        "wall_press": str(worlds_dir / "cobot2_scene_wall_press.sdf"),
        "mixed_lab": str(worlds_dir / "cobot2_scene_mixed_lab.sdf"),
    }
    gz_xacro = str(sim_share / "urdf" / "m0609_rg2_camera_gz.urdf.xacro")
    gz_ctrl_yaml = str(sim_share / "config" / "m0609_gz_controllers.yaml")
    dsr_gz_override_yaml = str(sim_share / "config" / "dsr_controller2_gz_override.yaml")
    conservative_yaml = str(sim_share / "config" / "sim_noise_conservative.yaml")

    args = [
        DeclareLaunchArgument(
            "scene",
            default_value="assistive",
            description="Preset scene: assistive | tabletop | real_scan | tools | fruits | wall_press | mixed_lab",
        ),
        DeclareLaunchArgument(
            "world",
            default_value="",
            description="Optional explicit SDF world file (overrides scene preset when non-empty)",
        ),
        DeclareLaunchArgument("sim_profile", default_value="ideal", description="ideal | conservative (worst-case noise/friction/latency)"),
        DeclareLaunchArgument("floor_z_m", default_value="0.099", description="Table surface Z in base_link (m): 0.099 default, 0.0295 real_scan"),
        DeclareLaunchArgument("zones_config", default_value="", description="Optional zones YAML path passed to task_executor_node"),
        DeclareLaunchArgument("host", default_value="127.0.0.1", description="DRCF emulator host"),
        DeclareLaunchArgument("rt_host", default_value="127.0.0.1", description="DRCF RT host parameter"),
        DeclareLaunchArgument("headless", default_value="false", description="Run gz sim headless server"),
        DeclareLaunchArgument("rviz", default_value="false", description="Launch RViz2"),
        DeclareLaunchArgument("rviz_config", default_value="", description="Optional RViz2 config (.rviz)"),
        DeclareLaunchArgument("start_executor", default_value="true", description="Launch cobot2_control task_executor_node"),
        DeclareLaunchArgument("auto_move_lookout", default_value="true", description="Move to lookout posture on startup"),
        DeclareLaunchArgument("start_estimator", default_value="true", description="Launch cobot2_perception grasp_estimator_node"),
        DeclareLaunchArgument("start_legacy_bridge", default_value="false", description="Launch /selected_object JSON bridge"),
        DeclareLaunchArgument("perception_mode", default_value="auto", description="auto | remote_seg | local_rgbd_pca"),
        DeclareLaunchArgument("enable_seg_gt", default_value="false", description="Enable Gazebo native segmentation sensor + SegmentAtPixel GT server"),
        DeclareLaunchArgument("enable_compressed_camera", default_value="true", description="Republish Gazebo RGB/Depth as /compressed and /compressedDepth via image_transport"),
        DeclareLaunchArgument("save_click_snapshot", default_value="false", description="Save opt-in per-click RGB-D/mask/GPG JSON snapshots under runs/live_clicks/"),
        DeclareLaunchArgument("grasp_algorithm", default_value="local_antipodal", description="local_antipodal | local_antipodal_6dof(_world|_hybrid) | gpg_6dof | pca_2d"),
        DeclareLaunchArgument("grasp_6dof_sampling_mode", default_value="", description="Optional override: camera_cone | world_z_cone | hybrid"),
        DeclareLaunchArgument("grasp_6dof_max_approach_z", default_value="-0.08", description="Max approach_axis.z (-0.08 pick default, 1.0 wall/horizontal)"),
        DeclareLaunchArgument("grasp_6dof_include_topdown_bonus", default_value="false", description="Include vertical topdown_bonus in camera_cone mode"),
        DeclareLaunchArgument("gz_joint_damping", default_value="5.0", description="M0609 joint_1..6 viscous damping for Gazebo DART stability (N*m*s/rad)"),
        DeclareLaunchArgument("gz_joint_friction", default_value="0.1", description="M0609 joint_1..6 Coulomb friction for Gazebo DART stability (N*m)"),
        DeclareLaunchArgument("self_filter_mode", default_value="urdf_mesh", description="urdf_mesh | z_slice"),
        DeclareLaunchArgument("enable_closed_loop_refine", default_value="true", description="Enable 2-step Pre-grasp Look-again"),
        DeclareLaunchArgument("record_bag", default_value="false", description="Record MCAP episode bags"),
        DeclareLaunchArgument("bag_profile", default_value="debug", description="debug | train"),
        DeclareLaunchArgument("bag_dir", default_value="", description="MCAP directory (empty = <workspace>/bag)"),
    ]

    gz_resource_env = SetEnvironmentVariable("GZ_SIM_RESOURCE_PATH", _build_gz_resource_path())

    dsr_urdf_cmd = Command([
        FindExecutable(name="xacro"), " ",
        PathJoinSubstitution([FindPackageShare("dsr_description2"), "xacro", "m0609.urdf.xacro"]),
        " host:=", LaunchConfiguration("host"),
        " port:=12345 rt_host:=", LaunchConfiguration("rt_host"),
        " mode:=virtual model:=m0609 update_rate:=100",
    ])
    dsr_robot_desc = {"robot_description": ParameterValue(dsr_urdf_cmd, value_type=str)}

    # sim_profile=conservative 시 실기 최악 조건(depth near=0.28m, sigma=5mm, pad mu=0.75) 주입
    # prepare_gz_urdf: 외부 dsr_description2를 복제/수정하지 않고 joint_1..6 <dynamics> 감쇠만 주입
    prepare_gz_urdf_bin = str(Path(get_package_prefix("cobot2_sim")) / "lib" / "cobot2_sim" / "prepare_gz_urdf")
    gz_urdf_cmd = Command([
        prepare_gz_urdf_bin,
        " --damping ", LaunchConfiguration("gz_joint_damping"),
        " --friction ", LaunchConfiguration("gz_joint_friction"),
        " ", gz_xacro,
        " --",
        " namespace:=dsr01/gz",
        " controllers_yaml:=", gz_ctrl_yaml,
        " depth_near_m:=", PythonExpression(["'0.28' if '", LaunchConfiguration("sim_profile"), "' == 'conservative' else '0.12'"]),
        " depth_noise_stddev:=", PythonExpression(["'0.005' if '", LaunchConfiguration("sim_profile"), "' == 'conservative' else '0.002'"]),
        " rg2_pad_mu:=", PythonExpression(["'0.75' if '", LaunchConfiguration("sim_profile"), "' == 'conservative' else '2.5'"]),
        " enable_seg_gt:=", LaunchConfiguration("enable_seg_gt"),
    ])
    gz_robot_desc = {"robot_description": ParameterValue(gz_urdf_cmd, value_type=str)}

    run_emulator = Node(
        package="dsr_bringup2",
        executable="run_emulator",
        namespace="dsr01",
        parameters=[{
            "name": "dsr01",
            "rate": 100,
            "standby": 5000,
            "command": True,
            "host": LaunchConfiguration("host"),
            "port": 12345,
            "mode": "virtual",
            "model": "m0609",
            "gripper": "none",
            "mobile": "none",
            "rt_host": LaunchConfiguration("rt_host"),
        }],
        output="screen",
    )

    dsr_control_node = Node(
        package="controller_manager",
        executable="ros2_control_node",
        namespace="dsr01",
        parameters=[
            dsr_robot_desc,
            {"update_rate": 100},
            PathJoinSubstitution([FindPackageShare("dsr_controller2"), "config", "dsr_controller2.yaml"]),
            dsr_gz_override_yaml,
        ],
        output="log",
    )

    dsr_jsb_spawner = Node(
        package="controller_manager",
        executable="spawner",
        namespace="dsr01",
        arguments=["joint_state_broadcaster", "-c", "controller_manager"],
    )
    dsr_ctrl_spawner = Node(
        package="controller_manager",
        executable="spawner",
        namespace="dsr01",
        arguments=["dsr_controller2", "-c", "controller_manager"],
    )
    delay_dsr_ctrl = RegisterEventHandler(
        OnProcessExit(target_action=dsr_jsb_spawner, on_exit=[dsr_ctrl_spawner])
    )

    # dsr_bringup2/gazebo_connection이 DRCF 가상 관절 상태를 /dsr01/gz/joint_states로 덮어쓰지 않도록 분리
    gazebo_connection = Node(
        package="dsr_bringup2",
        executable="gazebo_connection",
        namespace="dsr01",
        parameters=[{"model": "m0609"}],
        remappings=[("gz/joint_states", "gz_drcf_echo/joint_states")],
        output="log",
    )

    # /tf 및 camera_color_optical_frame의 단일 원본: 실제 물리 Gazebo 관절(/dsr01/gz/joint_states) + RG2 상태
    joint_state_pub = Node(
        package="joint_state_publisher",
        executable="joint_state_publisher",
        name="joint_state_publisher",
        parameters=[{
            "source_list": ["/dsr01/gz/joint_states", "/gripper_joint_states"],
            "rate": 100,
            "use_sim_time": True,
        }],
    )
    robot_state_pub = Node(
        package="robot_state_publisher",
        executable="robot_state_publisher",
        name="robot_state_publisher",
        parameters=[gz_robot_desc, {"use_sim_time": True}],
        output="log",
    )
    dsr_rsp = Node(
        package="robot_state_publisher",
        executable="robot_state_publisher",
        namespace="dsr01",
        name="dsr_robot_state_publisher",
        parameters=[dsr_robot_desc],
        remappings=[("/tf", "/dsr01/tf"), ("/tf_static", "/dsr01/tf_static")],
        output="log",
    )
    gz_rsp = Node(
        package="robot_state_publisher",
        executable="robot_state_publisher",
        namespace="dsr01/gz",
        name="gz_robot_state_publisher",
        parameters=[gz_robot_desc, {"use_sim_time": True}],
        remappings=[("/tf", "/dsr01/gz/tf"), ("/tf_static", "/dsr01/gz/tf_static")],
        output="log",
    )

    resolved_world = PythonExpression([
        "'", LaunchConfiguration("world"), "' if '", LaunchConfiguration("world"), "' != '' else ",
        repr(scene_map), ".get('", LaunchConfiguration("scene"), "', ", repr(scene_map["assistive"]), ")",
    ])
    gz_args_expr = PythonExpression([
        "'-r -s --headless-rendering -v 2 ' + '", resolved_world, "' if '",
        LaunchConfiguration("headless"), "' == 'true' else '-r -v 2 ' + '",
        resolved_world, "'"
    ])
    gz_sim = IncludeLaunchDescription(
        PythonLaunchDescriptionSource([FindPackageShare("ros_gz_sim"), "/launch/gz_sim.launch.py"]),
        launch_arguments={"gz_args": gz_args_expr}.items(),
    )

    # Event-driven spawn -> controller spawner -> perception + task executor
    gz_spawn_node = Node(
        package="ros_gz_sim",
        executable="create",
        output="screen",
        arguments=[
            "-topic", "/dsr01/gz/robot_description",
            "-name", "m0609_rg2",
            "-allow_renaming", "true",
            "-x", "0", "-y", "0", "-z", "0",
        ],
    )
    # Brief wait for Gazebo server world creation before invoking create
    start_gz_spawn = TimerAction(period=2.5, actions=[gz_spawn_node])

    gz_jsb_spawner = Node(
        package="controller_manager",
        executable="spawner",
        namespace="dsr01/gz",
        arguments=["joint_state_broadcaster", "--controller-manager", "controller_manager"],
        output="screen",
    )
    gz_pos_ctrl_spawner = Node(
        package="controller_manager",
        executable="spawner",
        namespace="dsr01/gz",
        arguments=["dsr_position_controller", "--controller-manager", "controller_manager"],
        output="screen",
    )
    on_spawn_done = RegisterEventHandler(
        OnProcessExit(
            target_action=gz_spawn_node,
            on_exit=[TimerAction(period=2.5, actions=[gz_jsb_spawner])],
        )
    )
    on_gz_jsb_ready = RegisterEventHandler(
        OnProcessExit(
            target_action=gz_jsb_spawner,
            on_exit=[gz_pos_ctrl_spawner],
        )
    )

    bridge_args = [
        "/clock@rosgraph_msgs/msg/Clock[gz.msgs.Clock",
        "/sim/wrist_d435i/image@sensor_msgs/msg/Image[gz.msgs.Image",
        "/sim/wrist_d435i/depth_image@sensor_msgs/msg/Image[gz.msgs.Image",
        "/sim/wrist_d435i/camera_info@sensor_msgs/msg/CameraInfo[gz.msgs.CameraInfo",
        "/sim/wrist_d435i/points@sensor_msgs/msg/PointCloud2[gz.msgs.PointCloudPacked",
        "/sim/wrist_wrench@geometry_msgs/msg/WrenchStamped[gz.msgs.Wrench",
        "/sim/rg2/rg2_finger_joint/cmd_pos@std_msgs/msg/Float64]gz.msgs.Double",
        "/sim/rg2/rg2_right_outer_knuckle_joint/cmd_pos@std_msgs/msg/Float64]gz.msgs.Double",
        "/sim/rg2/rg2_left_inner_knuckle_joint/cmd_pos@std_msgs/msg/Float64]gz.msgs.Double",
        "/sim/rg2/rg2_right_inner_knuckle_joint/cmd_pos@std_msgs/msg/Float64]gz.msgs.Double",
        "/sim/rg2/rg2_left_inner_finger_joint/cmd_pos@std_msgs/msg/Float64]gz.msgs.Double",
        "/sim/rg2/rg2_right_inner_finger_joint/cmd_pos@std_msgs/msg/Float64]gz.msgs.Double",
        "/sim/rg2/joint_states@sensor_msgs/msg/JointState[gz.msgs.Model",
        "/sim/switch_panel/joint_states@sensor_msgs/msg/JointState[gz.msgs.Model",
        "/sim/elevator_panel/joint_states@sensor_msgs/msg/JointState[gz.msgs.Model",
    ]
    ros_gz_bridge = Node(
        package="ros_gz_bridge",
        executable="parameter_bridge",
        name="cobot2_gz_bridge",
        arguments=bridge_args,
        remappings=[
            ("/sim/wrist_d435i/image", "/camera/color/image_raw"),
            ("/sim/wrist_d435i/depth_image", "/camera/aligned_depth_to_color/image_raw_f32"),
            ("/sim/wrist_d435i/camera_info", "/camera/color/camera_info"),
            ("/sim/wrist_d435i/points", "/camera/depth/color/points"),
        ],
        output="screen",
    )

    # 표준 depth_image_proc::ConvertMetricNode (32FC1 m -> 16UC1 mm, 실기 RealSense D435i 동일 포맷)
    # 내장 image_transport::Publisher가 /camera/aligned_depth_to_color/image_raw(16UC1)와
    # /camera/aligned_depth_to_color/image_raw/compressedDepth(16UC1; compressedDepth png)를 함께 발행.
    gz_depth_convert_container = ComposableNodeContainer(
        name="gz_depth_convert_container",
        namespace="",
        package="rclcpp_components",
        executable="component_container",
        composable_node_descriptions=[
            ComposableNode(
                package="depth_image_proc",
                plugin="depth_image_proc::ConvertMetricNode",
                name="gz_depth_to_16uc1",
                parameters=[{"use_sim_time": True}],
                remappings=[
                    ("image_raw", "/camera/aligned_depth_to_color/image_raw_f32"),
                    ("image", "/camera/aligned_depth_to_color/image_raw"),
                ],
            ),
        ],
        output="log",
    )

    # 표준 image_transport RGB JPEG 압축 퍼블리셔 (구독자 없을 시 인코딩 생략, 2PC Wi-Fi 대역폭 절감)
    gz_rgb_republisher = Node(
        package="image_transport",
        executable="republish",
        name="gz_rgb_republisher",
        parameters=[{
            "use_sim_time": True,
            "in_transport": "raw",
            "out_transport": "compressed",
        }],
        remappings=[
            ("in", "/camera/color/image_raw"),
            ("out/compressed", "/camera/color/image_raw/compressed"),
        ],
        condition=IfCondition(LaunchConfiguration("enable_compressed_camera")),
        output="log",
    )

    seg_gz_bridge = Node(
        package="ros_gz_bridge",
        executable="parameter_bridge",
        name="cobot2_seg_gz_bridge",
        arguments=[
            "/sim/wrist_d435i_seg/labels_map@sensor_msgs/msg/Image[gz.msgs.Image",
            "/sim/wrist_d435i_seg/colored_map@sensor_msgs/msg/Image[gz.msgs.Image",
        ],
        remappings=[
            ("/sim/wrist_d435i_seg/labels_map", "/camera/segmentation/labels_map"),
            ("/sim/wrist_d435i_seg/colored_map", "/camera/segmentation/colored_map"),
        ],
        condition=IfCondition(LaunchConfiguration("enable_seg_gt")),
        output="screen",
    )
    gz_seg_gt_node = Node(
        package="cobot2_sim",
        executable="gz_seg_gt_node",
        name="gz_seg_gt_node",
        parameters=[{"use_sim_time": True}],
        condition=IfCondition(LaunchConfiguration("enable_seg_gt")),
        output="screen",
    )

    gz_rg2_bridge = Node(
        package="cobot2_sim",
        executable="gz_rg2_bridge_node",
        name="gz_rg2_bridge",
        parameters=[{"use_sim_time": True}],
        output="screen",
    )
    # sim_profile에 따라 이상적(기본) 또는 보수적 YAML 파라미터를 단일 원본으로 로드
    ft_auto_tcp = PythonExpression([
        "False if ('", LaunchConfiguration("start_executor"), "' == 'true' and '",
        LaunchConfiguration("auto_move_lookout"), "' == 'true') else True"
    ])
    gz_ft_bridge_ideal = Node(
        package="cobot2_sim",
        executable="gz_ft_and_button_bridge",
        name="gz_ft_and_button_bridge",
        parameters=[{"auto_register_tcp": ft_auto_tcp, "use_sim_time": True}],
        condition=IfCondition(PythonExpression(["'", LaunchConfiguration("sim_profile"), "' != 'conservative'"])),
        output="screen",
    )
    gz_ft_bridge_conservative = Node(
        package="cobot2_sim",
        executable="gz_ft_and_button_bridge",
        name="gz_ft_and_button_bridge",
        parameters=[conservative_yaml, {"auto_register_tcp": ft_auto_tcp, "use_sim_time": True}],
        condition=IfCondition(PythonExpression(["'", LaunchConfiguration("sim_profile"), "' == 'conservative'"])),
        output="screen",
    )

    grasp_estimator = Node(
        package="cobot2_perception",
        executable="grasp_estimator_node",
        name="cobot2_grasp_estimator",
        parameters=[{
            "use_sim_time": True,
            "perception_mode": LaunchConfiguration("perception_mode"),
            "self_filter_mode": LaunchConfiguration("self_filter_mode"),
            "floor_z_m": LaunchConfiguration("floor_z_m"),
            "grasp_algorithm": LaunchConfiguration("grasp_algorithm"),
            "grasp_6dof_sampling_mode": LaunchConfiguration("grasp_6dof_sampling_mode"),
            "grasp_6dof_max_approach_z": ParameterValue(LaunchConfiguration("grasp_6dof_max_approach_z"), value_type=float),
            "grasp_6dof_include_topdown_bonus": ParameterValue(LaunchConfiguration("grasp_6dof_include_topdown_bonus"), value_type=bool),
            "save_click_snapshot": ParameterValue(LaunchConfiguration("save_click_snapshot"), value_type=bool),
        }],
        condition=IfCondition(LaunchConfiguration("start_estimator")),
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
            "use_sim_time": True,
            "environment": "gazebo",
            "use_rt_topics": True,
            "virtual_assume_grasp": False,
            "rg2_probe_timeout_s": 3.0,
            "auto_move_lookout": LaunchConfiguration("auto_move_lookout"),
            "enable_closed_loop_refine": LaunchConfiguration("enable_closed_loop_refine"),
            "zones_config": LaunchConfiguration("zones_config"),
            "record_bag": LaunchConfiguration("record_bag"),
            "bag_profile": LaunchConfiguration("bag_profile"),
            "bag_dir": LaunchConfiguration("bag_dir"),
        }],
        condition=IfCondition(LaunchConfiguration("start_executor")),
        output="screen",
    )

    on_gz_ctrl_ready = RegisterEventHandler(
        OnProcessExit(target_action=gz_pos_ctrl_spawner, on_exit=[grasp_estimator, legacy_bridge, task_executor])
    )

    rviz_node = Node(
        package="rviz2",
        executable="rviz2",
        arguments=["-d", LaunchConfiguration("rviz_config")],
        condition=IfCondition(
            PythonExpression(["'", LaunchConfiguration("rviz"), "' == 'true' and '", LaunchConfiguration("rviz_config"), "' != ''"])
        ),
        output="log",
    )
    rviz_node_default = Node(
        package="rviz2",
        executable="rviz2",
        condition=IfCondition(
            PythonExpression(["'", LaunchConfiguration("rviz"), "' == 'true' and '", LaunchConfiguration("rviz_config"), "' == ''"])
        ),
        output="log",
    )

    return LaunchDescription([
        *args,
        gz_resource_env,
        run_emulator,
        dsr_control_node,
        dsr_jsb_spawner,
        delay_dsr_ctrl,
        gazebo_connection,
        joint_state_pub,
        robot_state_pub,
        dsr_rsp,
        gz_rsp,
        gz_sim,
        start_gz_spawn,
        on_spawn_done,
        on_gz_jsb_ready,
        ros_gz_bridge,
        gz_depth_convert_container,
        gz_rgb_republisher,
        seg_gz_bridge,
        gz_rg2_bridge,
        gz_seg_gt_node,
        gz_ft_bridge_ideal,
        gz_ft_bridge_conservative,
        on_gz_ctrl_ready,
        rviz_node,
        rviz_node_default,
    ])
