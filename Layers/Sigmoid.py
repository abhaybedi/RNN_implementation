import numpy as np
from .Base import BaseLayer


class Sigmoid(BaseLayer):
    def __init__(self):
        super().__init__()

    def forward(self, input_tensor):
        self.activations = 1.0 / (1.0 + np.exp(-input_tensor))
        return self.activations

    def backward(self, error_tensor):
        return error_tensor * self.activations * (
            1.0 - self.activations
        )