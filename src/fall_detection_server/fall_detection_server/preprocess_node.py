"""Convert synchronized edge observations to classifier inputs."""

import rclpy
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy

from fall_detection_msgs.msg import PreprocessedFrame, SynchronizedFrame

from .utils.frame_preprocessing import pointcloud_input, select_skeleton
from .utils.tensor_utils import NUM_POINTS, POINT_DIMS


class PreprocessNode(Node):
    def __init__(self):
        super().__init__('preprocess_node')
        self._width = self.declare_parameter('image_width', 640).value
        self._height = self.declare_parameter('image_height', 480).value
        if self._width <= 0 or self._height <= 0:
            raise ValueError('image_width and image_height must be positive')
        use_edgerm = self.declare_parameter('use_edgerm', False).value
        url = self.declare_parameter('edgerm_url', '').value.strip()
        runtime = self.declare_parameter('edgerm_runtime_name', '').value.strip()
        subscription_options = {}
        if use_edgerm:
            if not url or not runtime:
                raise ValueError('EdgeRM requires edgerm_url and edgerm_runtime_name')
            from rmw_edgerm.middleware import Middleware
            subscription_options['middleware'] = Middleware(url, runtime)
        qos = QoSProfile(
            depth=10, history=HistoryPolicy.KEEP_LAST,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.VOLATILE,
        )
        self._pub = self.create_publisher(PreprocessedFrame, '/preprocessed/frame', qos)
        boundary_qos = qos
        if self.declare_parameter('synchronized_frame_best_effort', False).value:
            boundary_qos = QoSProfile(
                depth=qos.depth, history=qos.history,
                reliability=ReliabilityPolicy.BEST_EFFORT, durability=qos.durability,
            )
        self._sub = self.create_subscription(
            SynchronizedFrame, '/synchronized_frame', self._callback, boundary_qos,
            **subscription_options,
        )

    def _callback(self, msg):
        stamp = msg.pose.header.stamp
        self.get_logger().debug(f'SynchronizedFrame received rgb_stamp_ns={stamp.sec * 10**9 + stamp.nanosec}')
        output = PreprocessedFrame()
        output.header = msg.pose.header
        output.skeleton_2d = select_skeleton(msg.pose.persons, self._width, self._height).tolist()
        try:
            output.pointcloud_frame = pointcloud_input(msg.points).tolist()
        except (TypeError, ValueError) as exc:
            self.get_logger().warning(f'Invalid PointCloud2 layout: {exc}', throttle_duration_sec=5.0)
            output.pointcloud_frame = [0.0] * (NUM_POINTS * POINT_DIMS)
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
