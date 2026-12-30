"""Stage A orchestrator launch file (3 decoupled headless ROS 2 nodes)."""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare


def generate_launch_description() -> LaunchDescription:
    default_cfg = PathJoinSubstitution(
        [FindPackageShare("cobot2_orchestrator"), "config", "orchestrator_stage_a.yaml"]
    )
    params_file = LaunchConfiguration("params_file")
    use_legacy_adapters = LaunchConfiguration("use_legacy_adapters")
    use_voice_gateway = LaunchConfiguration("use_voice_gateway")
    gaze_transient_local = LaunchConfiguration("gaze_transient_local")

    return LaunchDescription(
        [
            DeclareLaunchArgument(
                "params_file",
                default_value=default_cfg,
                description="Path to orchestrator_stage_a.yaml parameter file.",
            ),
            DeclareLaunchArgument(
                "use_legacy_adapters",
                default_value="true",
                description="Launch gaze_scene_adapter_node for legacy JSON perception/gaze topics.",
            ),
            DeclareLaunchArgument(
                "use_voice_gateway",
                default_value="true",
                description="Launch headless voice_gateway_node with SubmitUtterance CLI input port.",
            ),
            DeclareLaunchArgument(
                "gaze_transient_local",
                default_value="false",
                description="Set true only when upstream /gaze/confirmed uses TRANSIENT_LOCAL QoS.",
            ),
            Node(
                package="cobot2_orchestrator",
                executable="voice_gateway_node",
                name="voice_gateway_node",
                output="screen",
                parameters=[params_file],
                condition=IfCondition(use_voice_gateway),
            ),
            Node(
                package="cobot2_orchestrator",
                executable="gaze_scene_adapter_node",
                name="gaze_scene_adapter_node",
                output="screen",
                parameters=[params_file, {"gaze_transient_local": gaze_transient_local}],
                condition=IfCondition(use_legacy_adapters),
            ),
            Node(
                package="cobot2_orchestrator",
                executable="task_orchestrator_node",
                name="task_orchestrator_node",
                output="screen",
                parameters=[params_file],
            ),
        ]
    )
