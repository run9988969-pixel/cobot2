import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def _find_default_python() -> str:
    """Auto-detect workspace .venv/bin/python so ROS 2 launch uses isolated ML deps cleanly."""
    venv_env = os.environ.get('VIRTUAL_ENV', '').strip()
    if venv_env:
        candidate = os.path.join(venv_env, 'bin', 'python')
        if os.path.isfile(candidate):
            return candidate

    pkg_share = get_package_share_directory('universal_seg_tools')
    cur = pkg_share
    for _ in range(5):
        candidate = os.path.join(cur, '.venv', 'bin', 'python')
        if os.path.isfile(candidate):
            return candidate
        parent = os.path.dirname(cur)
        if parent == cur:
            break
        cur = parent
    return ''


def _launch_setup(context, *args, **kwargs):
    params_file = LaunchConfiguration('params_file').perform(context).strip()
    namespace = LaunchConfiguration('namespace').perform(context).strip()
    image_topic = LaunchConfiguration('image_topic').perform(context).strip()
    python_exec = LaunchConfiguration('python_executable').perform(context).strip()
    if not python_exec:
        python_exec = _find_default_python()

    overrides = {
        'input_mode': ParameterValue(LaunchConfiguration('input_mode'), value_type=str),
        'image_transport': ParameterValue(LaunchConfiguration('image_transport'), value_type=str),
        'image_path': ParameterValue(LaunchConfiguration('image_path'), value_type=str),
        'file_publish_rate_hz': ParameterValue(LaunchConfiguration('file_publish_rate_hz'), value_type=float),
        'backend': ParameterValue(LaunchConfiguration('backend'), value_type=str),
        'model_path': ParameterValue(LaunchConfiguration('model_path'), value_type=str),
        'classes': ParameterValue(LaunchConfiguration('classes'), value_type=str),
        'device': ParameterValue(LaunchConfiguration('device'), value_type=str),
        'conf': ParameterValue(LaunchConfiguration('conf'), value_type=float),
        'iou': ParameterValue(LaunchConfiguration('iou'), value_type=float),
        'imgsz': ParameterValue(LaunchConfiguration('imgsz'), value_type=int),
        'publish_overlay': ParameterValue(LaunchConfiguration('publish_overlay'), value_type=bool),
        'overlay_preview_width': ParameterValue(LaunchConfiguration('preview_width'), value_type=int),
        'use_sensor_qos': ParameterValue(LaunchConfiguration('use_sensor_qos'), value_type=bool),
    }

    node_kwargs = {
        'package': 'universal_seg_tools',
        'executable': 'seg_node',
        'name': 'seg_node',
        'namespace': namespace,
        'output': 'screen',
        'parameters': [params_file, overrides],
        'remappings': [('image', image_topic)],
    }
    if python_exec:
        node_kwargs['prefix'] = [python_exec]

    return [Node(**node_kwargs)]


def generate_launch_description():
    default_params = os.path.join(
        get_package_share_directory('universal_seg_tools'),
        'config',
        'seg_params.yaml',
    )

    return LaunchDescription([
        DeclareLaunchArgument('namespace', default_value='', description='ROS 2 namespace'),
        DeclareLaunchArgument('params_file', default_value=default_params, description='Parameter YAML path'),
        DeclareLaunchArgument('input_mode', default_value='topic', description='"topic" or "file"'),
        DeclareLaunchArgument('image_transport', default_value='raw', description='"raw" or "compressed" (topic mode)'),
        DeclareLaunchArgument('image_topic', default_value='image', description='Remap source for relative "image" topic'),
        DeclareLaunchArgument('image_path', default_value='', description='Image path when input_mode:=file'),
        DeclareLaunchArgument('file_publish_rate_hz', default_value='1.0', description='Cached republish rate in file mode (0=once)'),
        DeclareLaunchArgument('backend', default_value='fastsam', description='Backend: fastsam or yoloe'),
        DeclareLaunchArgument('model_path', default_value='', description='Optional model weights path or filename'),
        DeclareLaunchArgument('classes', default_value='', description='Comma-separated text prompts (empty=prompt-free)'),
        DeclareLaunchArgument('device', default_value='cpu', description='Inference device (cpu, cuda:0, ...)'),
        DeclareLaunchArgument('conf', default_value='0.35', description='Confidence threshold'),
        DeclareLaunchArgument('iou', default_value='0.7', description='NMS IoU threshold'),
        DeclareLaunchArgument('imgsz', default_value='640', description='Inference image size'),
        DeclareLaunchArgument('publish_overlay', default_value='true', description='Publish seg/overlay preview'),
        DeclareLaunchArgument('preview_width', default_value='0', description='Overlay resize width (0=raw size)'),
        DeclareLaunchArgument('use_sensor_qos', default_value='true', description='true=BEST_EFFORT, false=RELIABLE'),
        DeclareLaunchArgument('python_executable', default_value='', description='Optional Python executable override (auto-detects .venv)'),
        OpaqueFunction(function=_launch_setup),
    ])
