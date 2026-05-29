import serial
import serial.serialutil

import rclpy
from rclpy.node import Node
from std_msgs.msg import Float32, Int32


class LightSerialNode(Node):
    def __init__(self):
        super().__init__("light_serial_node")

        self.declare_parameter("port", "/dev/ttyACM0")
        self.declare_parameter("baudrate", 115200)
        self.declare_parameter("max_raw", 4095.0)

        self.port = self.get_parameter("port").value
        self.baudrate = int(self.get_parameter("baudrate").value)
        self.max_raw = max(float(self.get_parameter("max_raw").value), 1.0)

        self.raw_pub = self.create_publisher(Int32, "light/raw", 10)
        self.normalized_pub = self.create_publisher(Float32, "light/normalized", 10)

        self.serial = serial.Serial(self.port, self.baudrate, timeout=0.05)
        self.get_logger().info(
            f"Reading light sensor serial data from {self.port} @ {self.baudrate}"
        )

        self.timer = self.create_timer(0.02, self.read_serial)

    def read_serial(self):
        try:
            while self.serial.in_waiting:
                line = self.serial.readline().decode("utf-8", errors="ignore").strip()
                self.publish_line(line)
        except serial.serialutil.SerialException as exc:
            self.get_logger().error(f"Serial read failed: {exc}")

    def publish_line(self, line):
        if not line:
            return

        if line.startswith("LIGHT,"):
            line = line.split(",", 1)[1]

        try:
            raw_value = int(line)
        except ValueError:
            self.get_logger().debug(f"Ignoring serial line: {line}")
            return

        raw_msg = Int32()
        raw_msg.data = raw_value
        self.raw_pub.publish(raw_msg)

        normalized_msg = Float32()
        normalized_msg.data = max(0.0, min(raw_value / self.max_raw, 1.0))
        self.normalized_pub.publish(normalized_msg)

    def destroy_node(self):
        if hasattr(self, "serial") and self.serial.is_open:
            self.serial.close()

        super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = LightSerialNode()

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
