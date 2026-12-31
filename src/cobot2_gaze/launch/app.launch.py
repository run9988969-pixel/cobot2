"""아이트래킹 앱과 스캔 노드를 함께 켠다. voice:=true면 음성 노드도 켜고, 말한 문장이 앱의 아래에 나온다.

앱에서 고르고 확인해야 로봇이 움직인다(작업 실행기와 손목 카메라가 켜져 있어야 한다).

얼굴과 시선 모델(torch, mediapipe, unigaze)이 있는 파이썬을 python으로 알려 준다. 앱은 시스템 파이썬(PyQt5)으로 켠다.
"""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, EmitEvent, ExecuteProcess, IncludeLaunchDescription, RegisterEventHandler
from launch.conditions import IfCondition
from launch.event_handlers import OnProcessExit
from launch.events import Shutdown
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from launch_ros.substitutions import FindPackageShare


def generate_launch_description() -> LaunchDescription:
    data_dir, python = LaunchConfiguration("data_dir"), LaunchConfiguration("python")
    app = Node(package="cobot2_gaze", executable="gaze_app", output="screen", sigterm_timeout="15", sigkill_timeout="10",
               parameters=[{"data_dir": ParameterValue(data_dir, value_type=str), "python": ParameterValue(python, value_type=str)}])
    return LaunchDescription([
        DeclareLaunchArgument("data_dir", default_value="", description="시선 자료 폴더 (비우면 ~/.local/share/cobot2/gaze)"),
        DeclareLaunchArgument("python", default_value="python3", description="시선 모델이 설치된 파이썬"),
        ExecuteProcess(cmd=[python, "-m", "cobot2_gaze.scan_node", "--ros-args", "-p", ["data_dir:='", data_dir, "'"]],
                       name="scan_node", output="screen", sigterm_timeout="10", sigkill_timeout="10"),
        app,
        DeclareLaunchArgument("voice", default_value="false", choices=["true", "false"], description="음성 노드도 켬. 모델 위치 등은 voice_dialog.launch.py의 인자를 그대로 준다"),
        IncludeLaunchDescription(PythonLaunchDescriptionSource(PathJoinSubstitution([FindPackageShare("cobot2_orchestrator"), "launch", "voice_dialog.launch.py"])),
                                 condition=IfCondition(LaunchConfiguration("voice"))),
        RegisterEventHandler(OnProcessExit(target_action=app, on_exit=[EmitEvent(event=Shutdown(reason="앱을 닫음"))])),
    ])
