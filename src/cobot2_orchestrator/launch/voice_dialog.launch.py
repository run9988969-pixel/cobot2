"""마이크로 하는 시선 대화를 켠다. 음성 노드 하나만 켜고, 시선 프로그램(cobot2_gaze)은 따로 켠다.

orchestrator_stage_a.launch.py와 함께 켤 때는 그쪽에 use_voice_gateway:=false를 준다. 음성 노드가 둘이면 같은 말이 두 번 나간다.
OPENAI_API_KEY 환경변수가 있어야 문장을 알아듣는다.
"""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from launch_ros.substitutions import FindPackageShare

TEXTS = dict(wake_word_model="호출어 모델 파일(.tflite)", live_text_model="Vosk 한국어 모델 폴더",
             speech_dir="안내 음성 파일 폴더 (비우면 알림음만)", mic_device="마이크 이름이나 번호 (비우면 자동)")


def generate_launch_description() -> LaunchDescription:
    params = {name: ParameterValue(LaunchConfiguration(name), value_type=str) for name in TEXTS}
    params["mic_near_peak"] = ParameterValue(LaunchConfiguration("mic_near_peak"), value_type=int)
    config = PathJoinSubstitution([FindPackageShare("cobot2_orchestrator"), "config", "orchestrator_stage_a.yaml"])
    return LaunchDescription([
        *(DeclareLaunchArgument(name, default_value="", description=text) for name, text in TEXTS.items()),
        DeclareLaunchArgument("mic_near_peak", default_value="4500", description="이보다 작은 소리는 멀리서 난 것으로 보고 버림 (최대 32767)"),
        DeclareLaunchArgument("window", default_value="false", description="음성 창(cobot2_hmi)도 켜기"),
        Node(package="cobot2_hmi", executable="voice_window", output="screen", condition=IfCondition(LaunchConfiguration("window"))),
        Node(package="cobot2_orchestrator", executable="voice_gateway_node", name="voice_gateway_node", output="screen",
             parameters=[config, params, {"gaze_dialog": True, "enable_mic": True}]),
    ])
