import numpy as np
from .Base import BaseLayer
from .FullyConnected import FullyConnected
from .TanH import TanH
from .Sigmoid import Sigmoid
import copy


class RNN(BaseLayer):
    def __init__(self, input_size, hidden_size, output_size):
        super().__init__()
        self.trainable = True
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size

        self._memorize = False
        self.hidden_state = np.zeros(hidden_size)

        # FC for hidden state: input is [hidden_state, input] -> hidden
        self.fc_hidden = FullyConnected(
            input_size + hidden_size, hidden_size
        )
        self.tanh = TanH()

        # FC for output: hidden -> output
        self.fc_output = FullyConnected(hidden_size, output_size)

        self._optimizer = None
        self._gradient_weights = None

    @property
    def memorize(self):
        return self._memorize

    @memorize.setter
    def memorize(self, value):
        self._memorize = value

    @property
    def optimizer(self):
        return self._optimizer

    @optimizer.setter
    def optimizer(self, opt):
        self._optimizer = opt
        self._optimizer_hidden = copy.deepcopy(opt)
        self._optimizer_output = copy.deepcopy(opt)

    @property
    def weights(self):
        return self.fc_hidden.weights

    @weights.setter
    def weights(self, value):
        self.fc_hidden.weights = value

    @property
    def gradient_weights(self):
        return self._gradient_weights

    @gradient_weights.setter
    def gradient_weights(self, value):
        self._gradient_weights = value

    def forward(self, input_tensor):
        batch_size = input_tensor.shape[0]
        self.input_tensor = input_tensor

        if not self._memorize:
            self.hidden_state = np.zeros(self.hidden_size)

        self.hidden_states = []
        self.tanh_activations = []
        self.fc_hidden_inputs = []
        self.fc_output_inputs = []

        output_tensor = np.zeros(
            (batch_size, self.output_size)
        )

        for t in range(batch_size):
            x_t = input_tensor[t]
            combined = np.hstack((self.hidden_state, x_t))
            combined = combined.reshape(1, -1)

            # Store for backward
            self.fc_hidden_inputs.append(combined)

            # Hidden FC
            fc_hidden_out = self.fc_hidden.forward(combined)
            # TanH
            hidden_activated = self.tanh.forward(fc_hidden_out)
            self.hidden_state = hidden_activated.flatten()

            self.hidden_states.append(self.hidden_state.copy())
            self.tanh_activations.append(
                self.tanh.activations.copy()
            )

            # Output FC
            hidden_for_output = self.hidden_state.reshape(1, -1)
            self.fc_output_inputs.append(hidden_for_output)
            output_t = self.fc_output.forward(hidden_for_output)
            output_tensor[t] = output_t.flatten()

        return output_tensor

    def backward(self, error_tensor):
        batch_size = error_tensor.shape[0]
        error_prev = np.zeros(
            (batch_size, self.input_size)
        )

        self._gradient_weights = np.zeros_like(
            self.fc_hidden.weights
        )
        gradient_output_weights = np.zeros_like(
            self.fc_output.weights
        )

        error_hidden = np.zeros((1, self.hidden_size))

        for t in reversed(range(batch_size)):
            # Output backward
            error_out_t = error_tensor[t].reshape(1, -1)

            # Restore fc_output input
            self.fc_output.input_tensor = np.hstack(
                (
                    self.fc_output_inputs[t],
                    np.ones((1, 1)),
                )
            )
            error_from_output = self.fc_output.backward(error_out_t)
            gradient_output_weights += self.fc_output.gradient_weights

            # Combine error from output and from future hidden
            error_h = error_from_output + error_hidden

            # TanH backward
            self.tanh.activations = self.tanh_activations[t]
            error_tanh = self.tanh.backward(error_h)

            # FC hidden backward
            self.fc_hidden.input_tensor = np.hstack(
                (
                    self.fc_hidden_inputs[t],
                    np.ones((1, 1)),
                )
            )
            error_combined = self.fc_hidden.backward(error_tanh)
            self._gradient_weights += self.fc_hidden.gradient_weights

            # Split error_combined into hidden and input parts
            error_hidden = error_combined[
                :, : self.hidden_size
            ]
            error_prev[t] = error_combined[
                :, self.hidden_size :
            ].flatten()

        # Update weights
        if self._optimizer is not None:
            self.fc_hidden.weights = (
                self._optimizer_hidden.calculate_update(
                    self.fc_hidden.weights, self._gradient_weights
                )
            )
            self.fc_output.weights = (
                self._optimizer_output.calculate_update(
                    self.fc_output.weights, gradient_output_weights
                )
            )

        return error_prev

    def calculate_regularization_loss(self):
        loss = 0
        if self._optimizer is not None:
            if hasattr(self._optimizer, "regularizer"):
                if self._optimizer.regularizer is not None:
                    loss += self._optimizer.regularizer.norm(
                        self.fc_hidden.weights
                    )
                    loss += self._optimizer.regularizer.norm(
                        self.fc_output.weights
                    )
        return loss

    def initialize(self, weights_initializer, bias_initializer):
        self.fc_hidden.initialize(
            weights_initializer, bias_initializer
        )
        self.fc_output.initialize(
            weights_initializer, bias_initializer
        )