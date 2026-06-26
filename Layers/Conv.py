import numpy as np
from scipy.signal import correlate2d, convolve2d
from .Base import BaseLayer
import copy


class Conv(BaseLayer):
    def __init__(self, stride_shape, convolution_shape, num_kernels):
        super().__init__()
        self.trainable = True
        self.num_kernels = num_kernels
        self.convolution_shape = convolution_shape

        if isinstance(stride_shape, int):
            self.stride_shape = (stride_shape,)
        else:
            self.stride_shape = stride_shape

        self.is_1d = len(convolution_shape) == 2

        self.weights = np.random.uniform(0, 1, (num_kernels, *convolution_shape))
        self.bias = np.random.uniform(0, 1, num_kernels)

        self._optimizer = None
        self._bias_optimizer = None
        self._gradient_weights = None
        self._gradient_bias = None

    @property
    def optimizer(self):
        return self._optimizer

    @optimizer.setter
    def optimizer(self, opt):
        self._optimizer = opt
        self._bias_optimizer = copy.deepcopy(opt)

    @property
    def gradient_weights(self):
        return self._gradient_weights

    @gradient_weights.setter
    def gradient_weights(self, value):
        self._gradient_weights = value

    @property
    def gradient_bias(self):
        return self._gradient_bias

    @gradient_bias.setter
    def gradient_bias(self, value):
        self._gradient_bias = value

    def forward(self, input_tensor):
        self.input_tensor = input_tensor
        batch_size = input_tensor.shape[0]
        num_channels = input_tensor.shape[1]

        if self.is_1d:
            input_length = input_tensor.shape[2]
            out_length = int(
                np.ceil(input_length / self.stride_shape[0])
            )
            output = np.zeros((batch_size, self.num_kernels, out_length))

            for b in range(batch_size):
                for k in range(self.num_kernels):
                    conv_result = np.zeros(input_length)
                    for c in range(num_channels):
                        conv_result += np.correlate(
                            input_tensor[b, c],
                            self.weights[k, c],
                            mode="same",
                        )
                    conv_result += self.bias[k]
                    output[b, k] = conv_result[:: self.stride_shape[0]]
        else:
            input_h = input_tensor.shape[2]
            input_w = input_tensor.shape[3]
            stride_h = self.stride_shape[0]
            stride_w = (
                self.stride_shape[1]
                if len(self.stride_shape) > 1
                else self.stride_shape[0]
            )
            out_h = int(np.ceil(input_h / stride_h))
            out_w = int(np.ceil(input_w / stride_w))
            output = np.zeros(
                (batch_size, self.num_kernels, out_h, out_w)
            )

            for b in range(batch_size):
                for k in range(self.num_kernels):
                    conv_result = np.zeros((input_h, input_w))
                    for c in range(num_channels):
                        conv_result += correlate2d(
                            input_tensor[b, c],
                            self.weights[k, c],
                            mode="same",
                        )
                    conv_result += self.bias[k]
                    output[b, k] = conv_result[::stride_h, ::stride_w]

        return output

    def backward(self, error_tensor):
        batch_size = error_tensor.shape[0]
        num_input_channels = self.input_tensor.shape[1]

        self._gradient_weights = np.zeros_like(self.weights)
        self._gradient_bias = np.zeros(self.num_kernels)

        if self.is_1d:
            input_length = self.input_tensor.shape[2]
            error_prev = np.zeros_like(self.input_tensor)

            for b in range(batch_size):
                for k in range(self.num_kernels):
                    upsampled = np.zeros(input_length)
                    upsampled[:: self.stride_shape[0]] = error_tensor[
                        b, k
                    ]

                    self._gradient_bias[k] += np.sum(
                        error_tensor[b, k]
                    )

                    for c in range(num_input_channels):
                        error_prev[b, c] += np.convolve(
                            upsampled,
                            self.weights[k, c],
                            mode="same",
                        )

                        pad_size = self.weights.shape[2] // 2
                        if self.weights.shape[2] % 2 == 0:
                            padded_input = np.pad(
                                self.input_tensor[b, c],
                                (pad_size, pad_size - 1),
                                mode="constant",
                            )
                        else:
                            padded_input = np.pad(
                                self.input_tensor[b, c],
                                (pad_size, pad_size),
                                mode="constant",
                            )
                        self._gradient_weights[k, c] += np.correlate(
                            padded_input, upsampled, mode="valid"
                        )
        else:
            input_h = self.input_tensor.shape[2]
            input_w = self.input_tensor.shape[3]
            stride_h = self.stride_shape[0]
            stride_w = (
                self.stride_shape[1]
                if len(self.stride_shape) > 1
                else self.stride_shape[0]
            )
            error_prev = np.zeros_like(self.input_tensor)

            for b in range(batch_size):
                for k in range(self.num_kernels):
                    upsampled = np.zeros((input_h, input_w))
                    upsampled[::stride_h, ::stride_w] = error_tensor[
                        b, k
                    ]

                    self._gradient_bias[k] += np.sum(
                        error_tensor[b, k]
                    )

                    for c in range(num_input_channels):
                        error_prev[b, c] += convolve2d(
                            upsampled,
                            self.weights[k, c],
                            mode="same",
                        )

                        kh = self.weights.shape[2]
                        kw = self.weights.shape[3]
                        pad_h = kh // 2
                        pad_w = kw // 2

                        if kh % 2 == 0:
                            pad_top, pad_bottom = pad_h, pad_h - 1
                        else:
                            pad_top, pad_bottom = pad_h, pad_h
                        if kw % 2 == 0:
                            pad_left, pad_right = pad_w, pad_w - 1
                        else:
                            pad_left, pad_right = pad_w, pad_w

                        padded_input = np.pad(
                            self.input_tensor[b, c],
                            (
                                (pad_top, pad_bottom),
                                (pad_left, pad_right),
                            ),
                            mode="constant",
                        )
                        self._gradient_weights[k, c] += correlate2d(
                            padded_input, upsampled, mode="valid"
                        )

        if self._optimizer is not None:
            self.weights = self._optimizer.calculate_update(
                self.weights, self._gradient_weights
            )
        if self._bias_optimizer is not None:
            self.bias = self._bias_optimizer.calculate_update(
                self.bias, self._gradient_bias
            )

        return error_prev

    def initialize(self, weights_initializer, bias_initializer):
        fan_in = np.prod(self.convolution_shape)
        fan_out = self.num_kernels * np.prod(
            self.convolution_shape[1:]
        )
        self.weights = weights_initializer.initialize(
            (self.num_kernels, *self.convolution_shape), fan_in, fan_out
        )
        self.bias = bias_initializer.initialize(
            (self.num_kernels,), fan_in, fan_out
        )