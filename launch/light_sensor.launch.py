from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    port = LaunchConfiguration("port")
    baudrate = LaunchConfiguration("baudrate")

    return LaunchDescription(
        [
            DeclareLaunchArgument("port", default_value="/dev/ttyACM0"),
            DeclareLaunchArgument("baudrate", default_value="115200"),
            Node(
                package="human_pose_openvino",
                executable="light_serial_node",
                name="light_serial_node",
                output="screen",
                parameters=[
                    {
                        "port": port,
                        "baudrate": baudrate,
                    }
                ],
            ),
        ]
    )
