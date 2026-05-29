from pathlib import Path
import time

import cv2
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from std_msgs.msg import Float32MultiArray
from cv_bridge import CvBridge
from ament_index_python.packages import get_package_share_directory
from ultralytics import YOLO


LOWER_BODY_KEYPOINTS = (
    ("ankle", (15, 16)),
    ("knee", (13, 14)),
    ("hip", (11, 12)),
)


class HumanPoseNode(Node):
    def __init__(self):
        super().__init__("human_pose_openvino_node")

        self.declare_parameter("camera_index", 0)
        self.declare_parameter("imgsz", 640)
        self.declare_parameter("conf", 0.25)
        self.declare_parameter("keypoint_conf", 0.30)  # 낮추면 더 잘 검출됨
        self.declare_parameter("min_keypoints", 3)
        self.declare_parameter("window_name", "")
        self.declare_parameter("frame_width", 1280)
        self.declare_parameter("frame_height", 720)
        self.declare_parameter("fps", 30)
        self.declare_parameter("fourcc", "MJPG")
        self.declare_parameter("distance_near_y_ratio", 0.90)
        self.declare_parameter("distance_near_m", 1.0)
        self.declare_parameter("distance_far_y_ratio", 0.45)
        self.declare_parameter("distance_far_m", 5.0)
        self.declare_parameter("camera_retry_period_sec", 1.0)

        self.camera_index = self.get_parameter("camera_index").value
        self.imgsz = self.get_parameter("imgsz").value
        self.conf = self.get_parameter("conf").value
        self.keypoint_conf = self.get_parameter("keypoint_conf").value
        self.min_keypoints = self.get_parameter("min_keypoints").value
        self.window_name = self.get_parameter("window_name").value
        self.frame_width = self.get_parameter("frame_width").value
        self.frame_height = self.get_parameter("frame_height").value
        self.fps = self.get_parameter("fps").value
        self.fourcc = self.get_parameter("fourcc").value
        self.distance_near_y_ratio = self.get_parameter("distance_near_y_ratio").value
        self.distance_near_m = self.get_parameter("distance_near_m").value
        self.distance_far_y_ratio = self.get_parameter("distance_far_y_ratio").value
        self.distance_far_m = self.get_parameter("distance_far_m").value
        self.camera_retry_period_sec = self.get_parameter(
            "camera_retry_period_sec"
        ).value

        if not self.window_name:
            self.window_name = f"YOLO26 Pose OpenVINO CPU - camera {self.camera_index}"

        package_dir = Path(get_package_share_directory("human_pose_openvino"))
        model_path = package_dir / "models" / "yolo26n-pose_openvino_model"

        self.get_logger().info(f"Loading model: {model_path}")

        self.model = YOLO(str(model_path))

        self.bridge = CvBridge()
        self.image_pub = self.create_publisher(Image, "human_pose/image", 10)
        self.distance_pub = self.create_publisher(
            Float32MultiArray,
            "human_pose/distances",
            10,
        )
        self.confidence_pub = self.create_publisher(
            Float32MultiArray,
            "human_pose/confidences",
            10,
        )

        self.cap = None
        self.next_camera_retry_time = 0.0
        self.open_camera(initial=True)

        self.timer = self.create_timer(0.03, self.timer_callback)

        self.get_logger().info("Human pose OpenVINO node started.")

    def open_camera(self, initial=False):
        if self.cap is not None:
            self.cap.release()

        self.cap = cv2.VideoCapture(self.camera_index, cv2.CAP_V4L2)

        if not self.cap.isOpened():
            self.cap.release()
            self.cap = None

            message = (
                f"Cannot open camera index {self.camera_index}; "
                "this node will keep retrying."
            )
            if initial:
                self.get_logger().warning(message)
            else:
                self.get_logger().debug(message)

            return False

        self.configure_camera()
        self.get_logger().info(f"Camera index {self.camera_index} opened.")
        return True

    def ensure_camera_open(self):
        if self.cap is not None and self.cap.isOpened():
            return True

        now = time.monotonic()
        if now < self.next_camera_retry_time:
            return False

        self.next_camera_retry_time = now + float(self.camera_retry_period_sec)
        return self.open_camera()

    def configure_camera(self):
        if self.fourcc:
            fourcc = cv2.VideoWriter_fourcc(*self.fourcc[:4])
            self.cap.set(cv2.CAP_PROP_FOURCC, fourcc)

        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.frame_width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.frame_height)
        self.cap.set(cv2.CAP_PROP_FPS, self.fps)

        actual_width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        actual_height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        actual_fps = self.cap.get(cv2.CAP_PROP_FPS)
        actual_fourcc = int(self.cap.get(cv2.CAP_PROP_FOURCC))
        actual_fourcc_text = "".join(
            chr((actual_fourcc >> 8 * i) & 0xFF) for i in range(4)
        )

        self.get_logger().info(
            "Camera %s configured: %dx%d @ %.1f fps, fourcc=%s"
            % (
                self.camera_index,
                actual_width,
                actual_height,
                actual_fps,
                actual_fourcc_text,
            )
        )

    def count_humans(self, result):
        if result.keypoints is None or result.keypoints.conf is None:
            return 0

        human_count = 0
        for person_conf in result.keypoints.conf:
            visible_points = (person_conf > self.keypoint_conf).sum().item()

            if visible_points >= self.min_keypoints:
                human_count += 1

        return human_count

    def keypoint_to_xy_conf(self, person_keypoints, index):
        point = person_keypoints[index]
        x = float(point[0].item())
        y = float(point[1].item())

        if len(point) > 2:
            conf = float(point[2].item())
        else:
            conf = 1.0

        return x, y, conf

    def select_lower_body_anchor(self, person_keypoints):
        for label, indices in LOWER_BODY_KEYPOINTS:
            visible_points = []

            for index in indices:
                x, y, conf = self.keypoint_to_xy_conf(person_keypoints, index)

                if conf > self.keypoint_conf:
                    visible_points.append((x, y, conf))

            if len(visible_points) == 2:
                x = (visible_points[0][0] + visible_points[1][0]) / 2.0
                y = (visible_points[0][1] + visible_points[1][1]) / 2.0
                conf = (visible_points[0][2] + visible_points[1][2]) / 2.0
                return x, y, conf, label

            if len(visible_points) == 1:
                x, y, conf = visible_points[0]
                return x, y, conf, label

        return None

    def estimate_distance_m(self, anchor_y, image_height):
        if image_height <= 0:
            return None

        near_y = float(self.distance_near_y_ratio)
        far_y = float(self.distance_far_y_ratio)

        if near_y == far_y:
            return None

        y_ratio = anchor_y / float(image_height)
        t = (y_ratio - far_y) / (near_y - far_y)
        t = max(0.0, min(1.0, t))

        return (
            self.distance_far_m
            + t * (self.distance_near_m - self.distance_far_m)
        )

    def get_person_confidences(self, result):
        if result.boxes is None or result.boxes.conf is None:
            return []

        return [float(conf.item()) for conf in result.boxes.conf]

    def estimate_person_distances(self, result, image_height, person_confidences):
        if result.keypoints is None or result.keypoints.data is None:
            return []

        distances = []

        for person_index, person_keypoints in enumerate(result.keypoints.data):
            anchor = self.select_lower_body_anchor(person_keypoints)

            if anchor is None:
                continue

            anchor_x, anchor_y, anchor_conf, anchor_label = anchor
            distance_m = self.estimate_distance_m(anchor_y, image_height)

            if distance_m is None:
                continue

            distances.append(
                {
                    "x": anchor_x,
                    "y": anchor_y,
                    "conf": anchor_conf,
                    "label": anchor_label,
                    "distance_m": distance_m,
                    "person_conf": (
                        person_confidences[person_index]
                        if person_index < len(person_confidences)
                        else None
                    ),
                }
            )

        return distances

    def timer_callback(self):
        if not self.ensure_camera_open():
            return

        ret, frame = self.cap.read()

        if not ret:
            self.get_logger().warning("Cannot read frame from camera.")
            self.cap.release()
            self.cap = None
            self.next_camera_retry_time = (
                time.monotonic() + float(self.camera_retry_period_sec)
            )
            return

        results = self.model.predict(
            source=frame,
            device="cpu",
            imgsz=self.imgsz,
            conf=self.conf,
            verbose=False
        )

        human_count = 0

        for result in results:
            human_count += self.count_humans(result)

        if results:
            annotated_frame = results[0].plot()
            person_confidences = self.get_person_confidences(results[0])
            person_distances = self.estimate_person_distances(
                results[0],
                annotated_frame.shape[0],
                person_confidences,
            )
        else:
            annotated_frame = frame.copy()
            person_confidences = []
            person_distances = []

        if human_count > 0:
            text = f"HUMANS: {human_count}"
        else:
            text = "NO HUMAN"

        cv2.putText(
            annotated_frame,
            text,
            (30, 50),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.0,
            (0, 0, 255) if human_count > 0 else (255, 255, 255),
            2
        )

        for index, person_distance in enumerate(person_distances, start=1):
            anchor_x = int(person_distance["x"])
            anchor_y = int(person_distance["y"])
            distance_m = person_distance["distance_m"]
            anchor_label = person_distance["label"]
            person_conf = person_distance["person_conf"]

            label_text = f"P{index} {distance_m:.2f}m ({anchor_label})"
            if person_conf is not None:
                label_text += f" conf={person_conf:.2f}"

            cv2.circle(annotated_frame, (anchor_x, anchor_y), 6, (0, 255, 255), -1)
            cv2.putText(
                annotated_frame,
                label_text,
                (anchor_x + 10, max(anchor_y - 10, 20)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 255),
                2,
            )

        distance_msg = Float32MultiArray()
        distance_msg.data = [
            float(person_distance["distance_m"])
            for person_distance in person_distances
        ]
        self.distance_pub.publish(distance_msg)

        confidence_msg = Float32MultiArray()
        confidence_msg.data = person_confidences
        self.confidence_pub.publish(confidence_msg)

        msg = self.bridge.cv2_to_imgmsg(annotated_frame, encoding="bgr8")
        self.image_pub.publish(msg)

        cv2.imshow(self.window_name, annotated_frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            rclpy.shutdown()

    def destroy_node(self):
        if hasattr(self, "cap") and self.cap is not None:
            self.cap.release()

        cv2.destroyAllWindows()

        super().destroy_node()


def main(args=None):
    rclpy.init(args=args)

    node = HumanPoseNode()

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()

        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
