"""시선 노드와 테이블 물체 노드를 함께 켠다. move_robot:=true면 로봇이 본 쪽으로 움직인다(작업 실행기가 켜져 있어야 한다).

시선 모델(torch, mediapipe, unigaze)이 있는 파이썬을 python으로 알려 준다. 가상환경을 켠 터미널이면 생략해도 된다.
"""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, EmitEvent, ExecuteProcess, RegisterEventHandler
from launch.event_handlers import OnProcessExit
from launch.events import Shutdown
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description() -> LaunchDescription:
    data_dir = LaunchConfiguration("data_dir")
    gaze = ExecuteProcess(cmd=[LaunchConfiguration("python"), "-m", "cobot2_gaze.gaze_node", "--ros-args", "-p", ["data_dir:='", data_dir, "'"], "-p", ["move_robot:=", LaunchConfiguration("move_robot")],
                               "-p", ["voice:=", LaunchConfiguration("voice")]],
                          name="gaze_node", output="screen", sigterm_timeout="10", sigkill_timeout="10")
    return LaunchDescription([
        DeclareLaunchArgument("data_dir", default_value="", description="시선 자료 폴더 (비우면 ~/.local/share/cobot2/gaze)"),
        DeclareLaunchArgument("python", default_value="python3", description="시선 모델이 설치된 파이썬"),
        DeclareLaunchArgument("move_robot", default_value="false", choices=["true", "false"], description="스페이스를 누르면 로봇이 본 쪽으로 움직임"),
        DeclareLaunchArgument("voice", default_value="false", choices=["true", "false"], description="말로 하는 요청을 받음 (음성 노드는 따로 켠다). move_robot과 함께면 말로 로봇이 움직임"),
        Node(package="cobot2_gaze", executable="table_scene_node", output="screen", parameters=[{"data_dir": ParameterValue(data_dir, value_type=str)}]),
        gaze,
        RegisterEventHandler(OnProcessExit(target_action=gaze, on_exit=[EmitEvent(event=Shutdown(reason="시선 창을 닫음"))])),
    ])
