from launch import LaunchDescription
from launch_ros.actions import Node


def generate_launch_description():
    return LaunchDescription([
        Node(package="voice_processing", executable="voice_app", output="screen"),
    ])
