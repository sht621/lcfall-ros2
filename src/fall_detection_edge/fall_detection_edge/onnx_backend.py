"""Static 640px YOLOv8m-pose export without embedded NMS."""
import cv2
import numpy as np
import onnxruntime as ort

from .pose_processing import prepare


class OnnxBackend:
    def __init__(self, path):
        options = ort.SessionOptions()
        options.intra_op_num_threads = 4
        options.add_session_config_entry('session.intra_op.allow_spinning', '0')
        self.session = ort.InferenceSession(path, options, providers=['CPUExecutionProvider'])
        self.input = self.session.get_inputs()[0]
        if self.input.shape != [1, 3, 640, 640]:
            raise ValueError('expected static NCHW 640x640 input')

    def infer(self, rgb):
        tensor, mapping = prepare(rgb, (640, 640, 3), {
            'pad_value': 114, 'channel_order': 'rgb', 'input_dtype': 'float32',
            'input_scale': 1 / 255, 'input_offset': 0,
        })
        output, = self.session.run(None, {self.input.name: tensor.transpose(0, 3, 1, 2)})
        if output.shape != (1, 56, 8400):
            raise ValueError('expected raw COCO17 YOLOv8 pose output')
        rows = output[0].T
        rows = rows[rows[:, 4] > 0.001].copy()
        rows[:, :2] -= rows[:, 2:4] / 2
        keep = cv2.dnn.NMSBoxes(rows[:, :4].tolist(), rows[:, 4].tolist(), 0.001, 0.7)
        rows = rows[np.asarray(keep, dtype=int).ravel()[:300]]
        rows[:, 2:4] += rows[:, :2]
        return rows, mapping

    def close(self):
        self.session = None
