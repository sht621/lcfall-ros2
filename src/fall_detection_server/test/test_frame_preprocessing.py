import struct

import numpy as np
import pytest
from fall_detection_msgs.msg import PersonPose
from sensor_msgs.msg import PointCloud2, PointField

from fall_detection_server.utils.frame_preprocessing import (
    pointcloud_input,
    sample_points,
    select_skeleton,
)


def person(x, bbox, score=0.9, keypoint_score=0.8):
    return PersonPose(bbox_xyxy=bbox, detection_score=score, keypoint_x=[x] * 17,
                      keypoint_y=[120.0] * 17, keypoint_score=[keypoint_score] * 17)


def test_largest_qualifying_person_and_normalization():
    small = person(64.0, [20., 20., 220., 220.])
    large = person(320.0, [20., 20., 320., 320.])
    rejected_bbox = person(1.0, [0., 0., 500., 440.], score=0.2)
    rejected_joints = person(1.0, [0., 0., 500., 440.], keypoint_score=0.2)
    output = select_skeleton([small, rejected_bbox, large, rejected_joints], 640, 480)
    assert output.shape == (51,) and output.dtype == np.float32
    np.testing.assert_allclose(output.reshape(17, 3), np.tile([0.5, 0.25, 0.8], (17, 1)))


def test_missing_joint_is_zero_but_finite_low_score_is_retained():
    pose = person(320.0, [20., 20., 320., 320.])
    pose.keypoint_x[0] = pose.keypoint_y[0] = pose.keypoint_score[0] = float('nan')
    pose.keypoint_score[1] = 0.2
    output = select_skeleton([pose], 640, 480).reshape(17, 3)
    np.testing.assert_array_equal(output[0], [0., 0., 0.])
    np.testing.assert_allclose(output[1], [0.5, 0.25, 0.2])
    assert np.isfinite(output).all()


def test_no_person_and_malformed_person_are_zero():
    np.testing.assert_array_equal(select_skeleton([], 640, 480), np.zeros(51))
    pose = person(320.0, [20., 20., 320., 320.])
    pose.keypoint_x[0] = float('nan')  # Partial missing joint violates the wire contract.
    np.testing.assert_array_equal(select_skeleton([pose], 640, 480), np.zeros(51))


@pytest.mark.parametrize('count', [0, 1, 255, 256, 257])
def test_point_sampling_boundaries(count):
    points = np.arange(1, count * 3 + 1, dtype=np.float32).reshape(count, 3)
    output = sample_points(points)
    assert output.shape == (768,) and output.dtype == np.float32
    assert np.isfinite(output).all()
    rows = output.reshape(256, 3)
    if count == 0:
        assert not output.any()
    elif count == 256:
        np.testing.assert_array_equal(rows, points)
    else:
        unique = set(map(tuple, rows))
        assert unique <= set(map(tuple, points))
        assert len(unique) == 256 if count > 256 else len(unique) < 256


def test_pointcloud_ignores_tag_padding_and_nonfinite_points():
    fields = [PointField(name=axis, offset=4 * index, datatype=PointField.FLOAT32, count=1)
              for index, axis in enumerate('xyz')]
    fields.append(PointField(name='tag', offset=12, datatype=PointField.UINT8, count=1))
    cloud = PointCloud2(
        width=1, height=3, fields=fields, is_bigendian=True, is_dense=True,
        point_step=13, row_step=16,
        data=b''.join(struct.pack('>fffBxxx', x, 2., 3., 7)
                      for x in [float('nan'), 1., float('inf')]),
    )
    output = pointcloud_input(cloud)
    np.testing.assert_array_equal(output.reshape(256, 3), np.tile([1., 2., 3.], (256, 1)))
    np.testing.assert_array_equal(pointcloud_input(PointCloud2()), np.zeros(768))
