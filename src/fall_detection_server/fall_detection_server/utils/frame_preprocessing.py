"""Convert edge observations to the existing classifier input format."""

import numpy as np
from sensor_msgs_py.point_cloud2 import dtype_from_fields

from .tensor_utils import NUM_POINTS, POINT_DIMS

NUM_KEYPOINTS = 17
KEYPOINT_DIMS = 3


def select_skeleton(persons, width, height, *, min_bbox_score=0.4,
                    min_bbox_area_ratio=0.03, min_mean_keypoint_score=0.4,
                    min_keypoint_score=0.4, min_keypoints=6):
    """Use the oc-demo launch thresholds and keep the largest qualifying bbox."""
    result = np.zeros((NUM_KEYPOINTS, KEYPOINT_DIMS), dtype=np.float32)
    best_area = 0.0
    for person in persons:
        bbox = np.asarray(person.bbox_xyxy, dtype=np.float64)
        score = person.detection_score
        if not np.isfinite(bbox).all() or not np.isfinite(score) or score < min_bbox_score:
            continue
        area = max(bbox[2] - bbox[0], 0) * max(bbox[3] - bbox[1], 0)
        if area <= best_area or area / (width * height) < min_bbox_area_ratio:
            continue

        joints = np.column_stack((person.keypoint_x, person.keypoint_y, person.keypoint_score)).astype(
            np.float32, copy=False,
        )
        present = np.isfinite(joints).all(axis=1)
        missing = np.isnan(joints).all(axis=1)
        if not (present | missing).all():
            continue  # Partial NaN or infinity violates the PersonPose contract.
        valid_scores = joints[present & (joints[:, 2] >= min_keypoint_score), 2]
        if valid_scores.size < min_keypoints or valid_scores.mean() < min_mean_keypoint_score:
            continue

        joints[missing] = 0
        joints[:, 0] /= width
        joints[:, 1] /= height
        result = joints
        best_area = area
    return result.ravel()


def sample_points(points):
    """Apply oc-demo's 256-point sampling to finite XYZ rows."""
    with np.errstate(over='ignore'):
        points = np.asarray(points, dtype=np.float32)
    points = points[np.isfinite(points).all(axis=1)]
    count = len(points)
    if count == 0:
        return np.zeros(NUM_POINTS * POINT_DIMS, dtype=np.float32)
    if count != NUM_POINTS:
        points = points[np.random.choice(count, NUM_POINTS, replace=count < NUM_POINTS)]
    return points.ravel()


def pointcloud_input(cloud):
    """Read XYZ from already transformed and cropped PointCloud2 records."""
    if not cloud.width or not cloud.height:
        return np.zeros(NUM_POINTS * POINT_DIMS, dtype=np.float32)

    fields = [field for field in cloud.fields if field.name in ('x', 'y', 'z')]
    if sorted(field.name for field in fields) != ['x', 'y', 'z'] or any(
        field.count != 1 for field in fields
    ):
        raise ValueError('PointCloud2 requires scalar x, y and z fields')
    if cloud.row_step < cloud.width * cloud.point_step:
        raise ValueError('PointCloud2 row_step is smaller than the point records')
    byte_order = '>' if cloud.is_bigendian else '<'
    try:
        dtype = dtype_from_fields(fields, point_step=cloud.point_step).newbyteorder(byte_order)
    except KeyError as exc:
        raise ValueError('unsupported PointCloud2 coordinate datatype') from exc
    records = np.ndarray((cloud.height, cloud.width), dtype=dtype, buffer=cloud.data,
                         strides=(cloud.row_step, cloud.point_step))
    return sample_points(np.column_stack([records[axis].ravel() for axis in ('x', 'y', 'z')]))
