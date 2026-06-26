import numpy as np
from .Base import BaseLayer


class FullyConnected(BaseLayer):
    def __init__(self, input_size, output_size):
        super().__init__()
        self.trainable = True
        self.input_size = input_size
        self.output_size = output_size
        self.weights = np.random.uniform(
            0, 1, (input_size + 1, output_size)
        )
        self._optimizer = None
        self._gradient_weights = None

    @property
    def optimizer(self):
        return self._optimizer

    @optimizer.setter
    def optimizer(self, opt):
        self._optimizer = opt

    @property
    def gradient_weights(self):
        return self._gradient_weights

    @gradient_weights.setter
    def gradient_weights(self, value):
        self._gradient_weights = value

    def forward(self, input_tensor):
        batch_size = input_tensor.shape[0]
        ones = np.ones((batch_size, 1))
        self.input_tensor = np.hstack((input_tensor, ones))
        output = self.input_tensor @ self.weights
        return output

    def backward(self, error_tensor):
        self._gradient_weights = self.input_tensor.T @ error_tensor
        error_prev = error_tensor @ self.weights.T
        error_prev = error_prev[:, :-1]

        if self._optimizer is not None:
            self.weights = self._optimizer.calculate_update(
                self.weights, self._gradient_weights
            )

        return error_prev

    def initialize(self, weights_initializer, bias_initializer):
        weights = weights_initializer.initialize(
            (self.input_size, self.output_size),
            self.input_size,
            self.output_size,
        )
        bias = bias_initializer.initialize(
            (1, self.output_size),
            self.input_size,
            self.output_size,
        )
        self.weights = np.vstack((weights, bias))