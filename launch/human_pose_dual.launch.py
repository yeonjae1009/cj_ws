from launch import LaunchDescription
from launch_ros.actions import Node


def pose_node(namespace, camera_index, window_name):
    return Node(
        package="human_pose_openvino",
        executable="human_pose_node",
        namespace=namespace,
        name="human_pose_openvino_node",
        output="screen",
        parameters=[
            {"camera_index": camera_index},
            {"imgsz": 640},
            {"conf": 0.25},
            {"keypoint_conf": 0.30},
            {"min_keypoints": 3},
            {"window_name": window_name},
            {"frame_width": 1280},
            {"frame_height": 720},
            {"fps": 30},
            {"fourcc": "MJPG"},
            # 거리 추정 파라미터 (y 좌표 비율과 실제 거리 매핑)
            {"distance_near_y_ratio": 0.90},
            {"distance_near_m": 1.0},
            {"distance_far_y_ratio": 0.45},
            {"distance_far_m": 5.0},
            {"camera_retry_period_sec": 1.0},
        ],
    )


def generate_launch_description():
    return LaunchDescription([
        pose_node("camera0", 0, "YOLO26 Pose - camera 0"),
        pose_node("camera1", 2, "YOLO26 Pose - camera 1"),
    ])
