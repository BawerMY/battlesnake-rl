"""ONNX Runtime wrapper with the same (logits, values) interface as the torch model."""

import numpy as np
import onnxruntime as ort


class OnnxNet:
    def __init__(self, path, threads=None):
        so = ort.SessionOptions()
        if threads:
            so.intra_op_num_threads = threads
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.path = path
        self.sess = ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])

    def __call__(self, planes, glob):
        if len(planes) == 0:
            return np.zeros((0, 3), np.float32), np.zeros((0, 4), np.float32)
        if planes.dtype == np.uint8:
            planes = planes.astype(np.float32) * (1.0 / 64)
        l, v = self.sess.run(None, {"planes": planes, "globals": glob})
        return l.astype(np.float32), v.astype(np.float32)
