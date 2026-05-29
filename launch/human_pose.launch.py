from launch import LaunchDescription
from launch_ros.actions import Node


def generate_launch_description():
    return LaunchDescription([
        Node(
            package="human_pose_openvino",
            executable="human_pose_node",
            name="human_pose_openvino_node",
            output="screen",
            parameters=[
                {"camera_index": 0},
                {"imgsz": 640},
                {"conf": 0.25},
                {"keypoint_conf": 0.30},
                {"min_keypoints": 3},
                {"frame_width": 1280},
                {"frame_height": 720},
                {"fps": 30},
                {"fourcc": "MJPG"},
                {"distance_near_y_ratio": 0.90},
                {"distance_near_m": 1.0},
                {"distance_far_y_ratio": 0.45},
                {"distance_far_m": 5.0},
                {"camera_retry_period_sec": 1.0},
            ],
        )
    ])
