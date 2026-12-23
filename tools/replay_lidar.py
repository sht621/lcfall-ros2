"""Replay nearest recorded RGB/LiDAR pairs at a controlled rate."""
import argparse
import sqlite3
import time

import cv2
import rclpy
from cv_bridge import CvBridge
from fall_detection_msgs.msg import PersonPose, PoseFrame
from rclpy.serialization import deserialize_message
from sensor_msgs.msg import Image, PointCloud2


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--synthetic', action='store_true')
    parser.add_argument('--hz', type=float, default=5)
    args = parser.parse_args()
    db = sqlite3.connect('file:/replay/bag.db3?mode=ro', uri=True)

    def index(topic):
        sql = ('SELECT messages.id, substr(data,5,8) FROM messages JOIN topics ON topics.id=topic_id '
               'WHERE name=? ORDER BY timestamp')
        return [(key, int.from_bytes(raw[:4], 'little') * 10**9 + int.from_bytes(raw[4:], 'little'))
                for key, raw in db.execute(sql, (topic,))]

    def read(key, cls):
        data, = db.execute('SELECT data FROM messages WHERE id=?', (key,)).fetchone()
        return deserialize_message(data, cls)

    images = index('/camera/color/image_raw')
    clouds = index('/livox/lidar')
    rclpy.init()
    node = rclpy.create_node('recorded_input')
    rgb = node.create_publisher(Image, '/camera/camera/color/image_raw', 10)
    lidar = node.create_publisher(PointCloud2, '/livox/lidar', 10)
    if args.synthetic:
        pose = node.create_publisher(PoseFrame, '/pose_frame', 10)
        person = PersonPose(bbox_xyxy=[200., 50., 400., 450.], detection_score=0.95,
                            keypoint_x=[280., 320.] * 8 + [300.],
                            keypoint_y=[float(70 + i * 20) for i in range(17)],
                            keypoint_score=[0.95] * 17)
    bridge = CvBridge()
    time.sleep(2)
    start = time.monotonic()
    for i, (key, timestamp) in enumerate(clouds):
        nearest, _ = min(images, key=lambda item: abs(item[1] - timestamp))
        image = read(nearest, Image)
        pixels = bridge.imgmsg_to_cv2(image, 'rgb8')
        small = cv2.resize(pixels, (640, 480), interpolation=cv2.INTER_AREA)
        rgb.publish(bridge.cv2_to_imgmsg(small, 'rgb8', header=image.header))
        lidar.publish(read(key, PointCloud2))
        if args.synthetic:
            pose.publish(PoseFrame(header=image.header, persons=[person]))
        time.sleep(max(0, start + (i + 1) / args.hz - time.monotonic()))
    print(len(clouds), time.monotonic() - start)
    rclpy.shutdown()


if __name__ == '__main__':
    main()
