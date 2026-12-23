"""Exact 3-input collection, with no second approximate synchronization."""
import time

from rclpy.node import Node
from rclpy.qos import ReliabilityPolicy
from sensor_msgs.msg import PointCloud2
from fall_detection_msgs.msg import FallDetectionResult, PoseFrame, SyncPairInfo, SynchronizedFrame
from .collector import Collector
from .common import Console, internal_qos, parameter, positive, run, stamp_ns, steady_timer


class FramePublisherNode(Node):
    def __init__(self):
        super().__init__('frame_publisher_node')
        self.console = Console(self)
        timeout = positive(parameter(self, 'pending_timeout_sec', 1.0), 'pending_timeout_sec')
        limits = {name: int(positive(parameter(self, name + '_buffer_size', 10), name))
                  for name in ('pairs', 'poses', 'points')}
        history = int(positive(parameter(self, 'duplicate_history_size', 256), 'duplicate_history_size'))
        if history < max(limits.values()):
            raise ValueError('duplicate_history_size must cover the pending buffers')
        # Start with empty volatile state. Source stamps need agree with each
        # other, not necessarily this process's wall clock. Restart the managed
        # pipeline together rather than inventing a source-time epoch fence.
        reliability = (ReliabilityPolicy.BEST_EFFORT
                       if parameter(self, 'synchronized_frame_best_effort', False)
                       else ReliabilityPolicy.RELIABLE)
        use_edgerm = parameter(self, 'use_edgerm', False)
        url = parameter(self, 'edgerm_url', '').strip()
        frame_runtime = parameter(self, 'edgerm_frame_runtime_name', '').strip()
        result_runtime = parameter(self, 'edgerm_result_runtime_name', '').strip()
        frame_options = {}
        result_options = {}
        if use_edgerm:
            if not url or not frame_runtime or not result_runtime or frame_runtime == result_runtime:
                raise ValueError('EdgeRM requires edgerm_url and distinct edgerm_frame_runtime_name '
                                 'and edgerm_result_runtime_name')
            from rmw_edgerm.middleware import Middleware
            frame_options['middleware'] = Middleware(url, frame_runtime)
            result_options['middleware'] = Middleware(url, result_runtime)
        self.publisher = self.create_publisher(
            SynchronizedFrame, '/synchronized_frame', internal_qos(reliability),
            **frame_options,
        )
        self.result_subscription = self.create_subscription(
            FallDetectionResult, '/fall_detection/result', self.show_result, internal_qos(),
            **result_options,
        )
        self.collector = Collector(limits, timeout, self.publish,
                                   lambda key, msg: self.console.show(key, msg, True), history)
        self.subscriptions_owned = [
            self.create_subscription(SyncPairInfo, '/sync/pair_info', self.pair, internal_qos()),
            self.create_subscription(PoseFrame, '/pose_frame', self.pose, internal_qos()),
            self.create_subscription(PointCloud2, '/points_roi', self.points, internal_qos()),
        ]
        self.expiry_timer = steady_timer(self, min(0.05, timeout / 4), self.expire)

    def key(self, stamp):
        return stamp_ns(stamp)

    def receive(self, kind, key_function, message):
        try:
            key = key_function()
        except ValueError as exc:
            self.console.show('stamp', str(exc), True)
            return
        self.collector.add(kind, key, message, time.monotonic())

    def pair(self, msg):
        self.receive('pairs', lambda: (self.key(msg.rgb_stamp), self.key(msg.lidar_stamp)), msg)

    def pose(self, msg):
        self.receive('poses', lambda: self.key(msg.header.stamp), msg)

    def points(self, msg):
        self.receive('points', lambda: self.key(msg.header.stamp), msg)

    def expire(self):
        self.collector.expire(time.monotonic())

    def show_result(self, msg):
        stamp = msg.header.stamp
        label = 'FALLING' if msg.prediction else 'NORMAL'
        print(
            f'Fall detection result: {label} confidence={msg.confidence:.6f} '
            f'rgb_stamp={stamp.sec}.{stamp.nanosec:09d}',
            flush=True,
        )

    def publish(self, pose, points):
        self.publisher.publish(SynchronizedFrame(pose=pose, points=points))
        self.get_logger().debug(f'SynchronizedFrame sent rgb_stamp_ns={stamp_ns(pose.header.stamp)}')
        self.console.show('ok', 'SynchronizedFrame published (exact original stamp pair)')


def main(args=None):
    run(FramePublisherNode, args)
