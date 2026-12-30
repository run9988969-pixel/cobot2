import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    pkg_share = get_package_share_directory('universal_seg_tools')
    seg_only_launch = os.path.join(pkg_share, 'launch', 'seg_only.launch.py')
    default_seg_params = os.path.join(pkg_share, 'config', 'seg_params.yaml')
    default_3d_params = os.path.join(pkg_share, 'config', 'mask_to_3d_params.yaml')

    return LaunchDescription([
        DeclareLaunchArgument('namespace', default_value='', description='Shared ROS 2 namespace'),
        DeclareLaunchArgument('seg_params_file', default_value=default_seg_params, description='seg_node YAML path'),
        DeclareLaunchArgument('mask_to_3d_params_file', default_value=default_3d_params, description='mask_to_3d_node YAML path'),

        # Input topic remappings (aligned depth must match RGB pixel coordinates 1:1).
        DeclareLaunchArgument('rgb_topic', default_value='/camera/color/image_raw', description='RGB input topic'),
        DeclareLaunchArgument('image_transport', default_value='raw', description='RGB transport: raw or compressed'),
        DeclareLaunchArgument(
            'depth_topic',
            default_value='/camera/aligned_depth_to_color/image_raw',
            description='Aligned numeric depth topic (16UC1 mm or 32FC1 m)',
        ),
        DeclareLaunchArgument(
            'camera_info_topic',
            default_value='/camera/aligned_depth_to_color/camera_info',
            description='CameraInfo matching the aligned depth/RGB frame',
        ),
        DeclareLaunchArgument('target_uv_topic', default_value='seg/target_uv', description='Optional gaze/click PointStamped topic'),

        # Segmentation options forwarded to seg_only.launch.py.
        DeclareLaunchArgument('backend', default_value='yoloe', description='Backend: fastsam or yoloe'),
        DeclareLaunchArgument('model_path', default_value='', description='Optional model weights path or filename'),
        DeclareLaunchArgument('classes', default_value='', description='Comma-separated text prompts (empty=prompt-free)'),
        DeclareLaunchArgument('device', default_value='cpu', description='Inference device (cpu, cuda:0, ...)'),
        DeclareLaunchArgument('conf', default_value='0.3', description='Confidence threshold'),
        DeclareLaunchArgument('imgsz', default_value='640', description='Inference image size'),
        DeclareLaunchArgument('publish_overlay', default_value='true', description='Publish seg/overlay preview'),

        # 3D reconstruction & target selection options.
        DeclareLaunchArgument('target_select_mode', default_value='highest_score', description='highest_score | class_name | center | point_uv'),
        DeclareLaunchArgument('target_class', default_value='', description='Class label for class_name mode'),
        DeclareLaunchArgument('min_depth_m', default_value='0.15', description='Min valid depth [m]'),
        DeclareLaunchArgument('max_depth_m', default_value='4.0', description='Max valid depth [m]'),
        DeclareLaunchArgument('erode_px', default_value='3', description='Mask erosion radius [px]'),
        DeclareLaunchArgument('voxel_size_m', default_value='0.01', description='Voxel downsample size [m]'),
        DeclareLaunchArgument('max_depth_dt_s', default_value='0.10', description='Max |t_depth - t_seg| [s]'),
        DeclareLaunchArgument('publish_detections_3d', default_value='true', description='Publish seg/detections_3d'),
        DeclareLaunchArgument('publish_empty_cloud', default_value='false', description='Publish empty PointCloud2 when no target'),
        DeclareLaunchArgument('use_sensor_qos', default_value='true', description='true=BEST_EFFORT, false=RELIABLE (RealSense/RViz default)'),

        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(seg_only_launch),
            launch_arguments={
                'namespace': LaunchConfiguration('namespace'),
                'params_file': LaunchConfiguration('seg_params_file'),
                'input_mode': 'topic',
                'image_transport': LaunchConfiguration('image_transport'),
                'image_topic': LaunchConfiguration('rgb_topic'),
                'backend': LaunchConfiguration('backend'),
                'model_path': LaunchConfiguration('model_path'),
                'classes': LaunchConfiguration('classes'),
                'device': LaunchConfiguration('device'),
                'conf': LaunchConfiguration('conf'),
                'imgsz': LaunchConfiguration('imgsz'),
                'publish_overlay': LaunchConfiguration('publish_overlay'),
                'use_sensor_qos': LaunchConfiguration('use_sensor_qos'),
            }.items(),
        ),
        Node(
            package='universal_seg_tools',
            executable='mask_to_3d_node',
            name='mask_to_3d_node',
            namespace=LaunchConfiguration('namespace'),
            output='screen',
            parameters=[
                LaunchConfiguration('mask_to_3d_params_file'),
                {
                    'target_select_mode': ParameterValue(LaunchConfiguration('target_select_mode'), value_type=str),
                    'target_class': ParameterValue(LaunchConfiguration('target_class'), value_type=str),
                    'min_depth_m': ParameterValue(LaunchConfiguration('min_depth_m'), value_type=float),
                    'max_depth_m': ParameterValue(LaunchConfiguration('max_depth_m'), value_type=float),
                    'erode_px': ParameterValue(LaunchConfiguration('erode_px'), value_type=int),
                    'voxel_size_m': ParameterValue(LaunchConfiguration('voxel_size_m'), value_type=float),
                    'max_depth_dt_s': ParameterValue(LaunchConfiguration('max_depth_dt_s'), value_type=float),
                    'publish_detections_3d': ParameterValue(LaunchConfiguration('publish_detections_3d'), value_type=bool),
                    'publish_empty_cloud': ParameterValue(LaunchConfiguration('publish_empty_cloud'), value_type=bool),
                    'use_sensor_qos': ParameterValue(LaunchConfiguration('use_sensor_qos'), value_type=bool),
                },
            ],
            remappings=[
                ('depth/image_rect_raw', LaunchConfiguration('depth_topic')),
                ('depth/camera_info', LaunchConfiguration('camera_info_topic')),
                ('seg/target_uv', LaunchConfiguration('target_uv_topic')),
            ],
        ),
    ])
