import numpy as np
from .Base import BaseLayer
import copy


class BatchNormalization(BaseLayer):
    def __init__(self, channels):
        super().__init__()
        self.trainable = True
        self.channels = channels
        self.initialize(None, None)

        self._optimizer = None
        self._bias_optimizer = None
        self._gradient_weights = None
        self._gradient_bias = None

        self.moving_mean = None
        self.moving_var = None
        self.decay = 0.8

    def initialize(self, weights_initializer=None, bias_initializer=None):
        self.weights = np.ones(self.channels)
        self.bias = np.zeros(self.channels)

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

    def reformat(self, tensor):
        if tensor.ndim == 4:
            # Image-like to vector-like: (B, C, H, W) -> (B*H*W, C)
            B, C, H, W = tensor.shape
            self._reshape_dims = (B, C, H, W)
            tensor = tensor.reshape(B, C, H * W)
            tensor = tensor.transpose(0, 2, 1)
            tensor = tensor.reshape(B * H * W, C)
            return tensor
        elif tensor.ndim == 2:
            # Vector-like to image-like: (B*H*W, C) -> (B, C, H, W)
            B, C, H, W = self._reshape_dims
            tensor = tensor.reshape(B, H * W, C)
            tensor = tensor.transpose(0, 2, 1)
            tensor = tensor.reshape(B, C, H, W)
            return tensor

    def forward(self, input_tensor):
        self.is_conv = input_tensor.ndim == 4

        if self.is_conv:
            input_tensor = self.reformat(input_tensor)

        if self.testing_phase:
            self.input_normalized = (
                input_tensor - self.moving_mean
            ) / np.sqrt(self.moving_var + np.finfo(float).eps)
            output = self.weights * self.input_normalized + self.bias
        else:
            self.mean = np.mean(input_tensor, axis=0)
            self.var = np.var(input_tensor, axis=0)

            if self.moving_mean is None:
                self.moving_mean = self.mean.copy()
                self.moving_var = self.var.copy()
            else:
                self.moving_mean = (
                    self.decay * self.moving_mean
                    + (1 - self.decay) * self.mean
                )
                self.moving_var = (
                    self.decay * self.moving_var
                    + (1 - self.decay) * self.var
                )

            self.input_normalized = (
                input_tensor - self.mean
            ) / np.sqrt(self.var + np.finfo(float).eps)
            output = self.weights * self.input_normalized + self.bias

        self.input_tensor_normalized = input_tensor

        if self.is_conv:
            output = self.reformat(output)

        return output

    def backward(self, error_tensor):
        if self.is_conv:
            error_tensor = self.reformat(error_tensor)

        self._gradient_weights = np.sum(
            error_tensor * self.input_normalized, axis=0
        )
        self._gradient_bias = np.sum(error_tensor, axis=0)

        # Use the helper function if available, otherwise compute manually
        try:
            from Helpers import compute_bn_gradients

            input_tensor = self.input_tensor_normalized
            error_prev = compute_bn_gradients(
                error_tensor,
                input_tensor,
                self.weights,
                self.mean,
                self.var,
            )
        except ImportError:
            # Manual computation
            n = error_tensor.shape[0]
            eps = np.finfo(float).eps
            std_inv = 1.0 / np.sqrt(self.var + eps)

            dx_norm = error_tensor * self.weights
            dvar = np.sum(
                dx_norm
                * (self.input_tensor_normalized - self.mean)
                * (-0.5)
                * (self.var + eps) ** (-1.5),
                axis=0,
            )
            dmean = np.sum(
                dx_norm * (-std_inv), axis=0
            ) + dvar * np.mean(
                -2.0
                * (self.input_tensor_normalized - self.mean),
                axis=0,
            )
            error_prev = (
                dx_norm * std_inv
                + dvar * 2.0
                * (self.input_tensor_normalized - self.mean)
                / n
                + dmean / n
            )

        if self._optimizer is not None:
            self.weights = self._optimizer.calculate_update(
                self.weights, self._gradient_weights
            )
        if self._bias_optimizer is not None:
            self.bias = self._bias_optimizer.calculate_update(
                self.bias, self._gradient_bias
            )

        if self.is_conv:
            error_prev = self.reformat(error_prev)

        return error_prev