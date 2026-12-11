"""Temporary zero-input preprocessing for distributed transport validation."""

import rclpy
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy

from fall_detection_msgs.msg import PreprocessedFrame, SynchronizedFrame


class PreprocessNode(Node):
    def __init__(self):
        super().__init__('preprocess_node')
        qos = QoSProfile(
            depth=10, history=HistoryPolicy.KEEP_LAST,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.VOLATILE,
        )
        self._pub = self.create_publisher(PreprocessedFrame, '/preprocessed/frame', qos)
        self._sub = self.create_subscription(
            SynchronizedFrame, '/synchronized_frame', self._callback, qos,
        )
        self.get_logger().warning(
            'TEMPORARY INPUT: publishing 51 skeleton zeros and 768 point-cloud zeros '
            'per received frame. Results are not real-person fall detections.'
        )

    def _callback(self, msg):
        output = PreprocessedFrame()
        output.header = msg.pose.header
        output.skeleton_2d = [0.0] * 51
        output.pointcloud_frame = [0.0] * 768
        self._pub.publish(output)


def main(args=None):
    rclpy.init(args=args)
    node = None
    try:
        node = PreprocessNode()
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
