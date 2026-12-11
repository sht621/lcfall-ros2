from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, EmitEvent, RegisterEventHandler
from launch.event_handlers import OnProcessExit
from launch.events import Shutdown
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    share = Path(get_package_share_directory('fall_detection_server'))
    preprocess = Node(
        package='fall_detection_server', executable='preprocess_node',
        name='preprocess_node', output='screen',
        parameters=[LaunchConfiguration('params_file')],
    )
    inference = Node(
        package='fall_detection_server', executable='inference_node',
        name='inference_node', output='screen',
        parameters=[LaunchConfiguration('params_file')],
    )
    return LaunchDescription([
        DeclareLaunchArgument('params_file', default_value=str(share / 'config/server.yaml')),
        RegisterEventHandler(OnProcessExit(
            target_action=inference,
            on_exit=[EmitEvent(event=Shutdown(reason='inference_node exited; see error log'))],
        )),
        RegisterEventHandler(OnProcessExit(
            target_action=preprocess,
            on_exit=[EmitEvent(event=Shutdown(reason='preprocess_node exited; see error log'))],
        )),
        preprocess,
        inference,
    ])
