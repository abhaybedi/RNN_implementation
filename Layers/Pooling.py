import numpy as np
from .Base import BaseLayer


class Pooling(BaseLayer):
    def __init__(self, stride_shape, pooling_shape):
        super().__init__()
        self.stride_shape = stride_shape
        self.pooling_shape = pooling_shape

    def forward(self, input_tensor):
        self.input_tensor = input_tensor
        batch_size, channels, input_h, input_w = input_tensor.shape
        pool_h, pool_w = self.pooling_shape
        stride_h, stride_w = self.stride_shape

        out_h = (input_h - pool_h) // stride_h + 1
        out_w = (input_w - pool_w) // stride_w + 1

        output = np.zeros((batch_size, channels, out_h, out_w))
        self.max_indices = np.zeros(
            (batch_size, channels, out_h, out_w, 2), dtype=int
        )

        for b in range(batch_size):
            for c in range(channels):
                for i in range(out_h):
                    for j in range(out_w):
                        h_start = i * stride_h
                        w_start = j * stride_w
                        window = input_tensor[
                            b,
                            c,
                            h_start : h_start + pool_h,
                            w_start : w_start + pool_w,
                        ]
                        max_idx = np.unravel_index(
                            np.argmax(window), window.shape
                        )
                        self.max_indices[b, c, i, j] = [
                            h_start + max_idx[0],
                            w_start + max_idx[1],
                        ]
                        output[b, c, i, j] = window[max_idx]

        return output

    def backward(self, error_tensor):
        batch_size, channels, out_h, out_w = error_tensor.shape
        error_prev = np.zeros_like(self.input_tensor)

        for b in range(batch_size):
            for c in range(channels):
                for i in range(out_h):
                    for j in range(out_w):
                        h_idx, w_idx = self.max_indices[b, c, i, j]
                        error_prev[b, c, h_idx, w_idx] += error_tensor[
                            b, c, i, j
                        ]

        return error_prev