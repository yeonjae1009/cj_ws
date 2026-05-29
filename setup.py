from setuptools import setup
import os
from glob import glob

package_name = 'human_pose_openvino'

setup(
    name=package_name,
    version='0.0.0',
    packages=[package_name],
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        (os.path.join("share", package_name, "launch"), glob("launch/*.launch.py")),
        (
            os.path.join("share", package_name, "models", "yolo26n-pose_openvino_model"),
            glob("models/yolo26n-pose_openvino_model/*"),
        ),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='robotics',
    maintainer_email='angela1009@uos.ac.kr',
    description="YOLO26 pose OpenVINO human detection node for ROS2 Humble",
    license="MIT",
    tests_require=["pytest"],
    entry_points={
        "console_scripts": [
            "human_pose_node = human_pose_openvino.human_pose_node:main",
            "light_serial_node = human_pose_openvino.light_serial_node:main",
        ],
    },
)
