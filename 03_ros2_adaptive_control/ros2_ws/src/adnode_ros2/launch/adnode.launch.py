"""Launch file for the AD-NODE controller node.

Usage:
    ros2 launch adnode_ros2 adnode.launch.py \\
        reference_csv:=/path/to/raceline.csv \\
        checkpoint_path:=/path/to/phase2.pt
"""
import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    pkg_share = get_package_share_directory('adnode_ros2')
    default_params = os.path.join(pkg_share, 'config', 'adnode_params.yaml')

    return LaunchDescription([
        DeclareLaunchArgument(
            'params_file', default_value=default_params,
            description='YAML with all adnode_controller params.'),
        DeclareLaunchArgument(
            'reference_csv', default_value='',
            description='Path to raceline.csv (overrides params_file).'),
        DeclareLaunchArgument(
            'checkpoint_path', default_value='',
            description='Path to AD-NODE checkpoint (.pt) (overrides params_file).'),
        Node(
            package='adnode_ros2',
            executable='adnode_node',
            name='adnode_controller',
            output='screen',
            parameters=[
                LaunchConfiguration('params_file'),
                {
                    'reference_csv': LaunchConfiguration('reference_csv'),
                    'checkpoint_path': LaunchConfiguration('checkpoint_path'),
                },
            ],
        ),
    ])
