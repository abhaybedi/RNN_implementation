import numpy as np


class Optimizer:
    def __init__(self):
        self.regularizer = None

    def add_regularizer(self, regularizer):
        self.regularizer = regularizer


class Sgd(Optimizer):
    def __init__(self, learning_rate):
        super().__init__()
        self.learning_rate = learning_rate

    def calculate_update(self, weight_tensor, gradient_tensor):
        if self.regularizer is not None:
            weight_tensor = weight_tensor - self.learning_rate * (
                self.regularizer.calculate_gradient(weight_tensor)
            )
        return weight_tensor - self.learning_rate * gradient_tensor


class SgdWithMomentum(Optimizer):
    def __init__(self, learning_rate, momentum_rate):
        super().__init__()
        self.learning_rate = learning_rate
        self.momentum_rate = momentum_rate
        self.velocity = None

    def calculate_update(self, weight_tensor, gradient_tensor):
        if self.velocity is None:
            self.velocity = np.zeros_like(weight_tensor)
        self.velocity = (
            self.momentum_rate * self.velocity
            - self.learning_rate * gradient_tensor
        )
        if self.regularizer is not None:
            weight_tensor = weight_tensor - self.learning_rate * (
                self.regularizer.calculate_gradient(weight_tensor)
            )
        return weight_tensor + self.velocity


class Adam(Optimizer):
    def __init__(self, learning_rate, mu, rho):
        super().__init__()
        self.learning_rate = learning_rate
        self.mu = mu
        self.rho = rho
        self.v = None
        self.r = None
        self.k = 0

    def calculate_update(self, weight_tensor, gradient_tensor):
        if self.v is None:
            self.v = np.zeros_like(weight_tensor)
            self.r = np.zeros_like(weight_tensor)

        self.k += 1
        self.v = self.mu * self.v + (1 - self.mu) * gradient_tensor
        self.r = self.rho * self.r + (1 - self.rho) * (
            gradient_tensor ** 2
        )

        v_hat = self.v / (1 - self.mu ** self.k)
        r_hat = self.r / (1 - self.rho ** self.k)

        if self.regularizer is not None:
            weight_tensor = weight_tensor - self.learning_rate * (
                self.regularizer.calculate_gradient(weight_tensor)
            )

        return weight_tensor - self.learning_rate * v_hat / (
            np.sqrt(r_hat) + np.finfo(float).eps
        )