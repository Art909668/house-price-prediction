from Ai.perceptron.my_functions import *
import numpy as np

class DenseLayer:

    def __init__(self, in_vector_size, neuron_number, activate_function):
        self.in_vector_size = in_vector_size
        self.neuron_number = neuron_number
        self.bias = np.random.randn(self.neuron_number)
        self.weights = np.random.randn(in_vector_size, self.neuron_number)
        self.learning_rate = 0.001
        self.activate_function = activate_function
        self.neuron_total_function = None
        self.neuron_total = None
        self.inputs = None

    def forward(self, inputs):
        self.inputs = inputs
        self.neuron_total = np.dot(inputs, self.weights) + self.bias
        if self.activate_function == 'relu':
            self.neuron_total_function = relu(self.neuron_total)
        elif self.activate_function == 'sigmoid':
            self.neuron_total_function = sigmoid(self.neuron_total)
        return self.neuron_total, self.neuron_total_function

    def backward(self, dl_dy):
        delta = None
        if dl_dy.shape != self.neuron_total_function.shape:
            raise ValueError("Incorrect gradient shape")
        if self.activate_function == 'relu':
            delta = dl_dy * relu_derivative(self.neuron_total_function)
        elif self.activate_function == 'sigmoid':
            delta = dl_dy * sigmoid_derivative(self.neuron_total_function)
        dl_dx = np.dot(delta, self.weights.T)
        self.weights -= self.learning_rate * np.dot(self.inputs.T, delta)
        self.bias -= self.learning_rate * np.sum(delta, axis=0)
        return dl_dx

class NeuralNetwork:

    def __init__(self):
        self.layers = []

    def add(self, layer):
        self.layers.append(layer)

    def forward(self, inputs):
        out = inputs
        for layer in self.layers:
            _, out = layer.forward(out)
        return out

    def backward(self, loss_grad):
        dl_dy = loss_grad
        #print('dl_dy', dl_dy)
        for layer in reversed(self.layers):
            dl_dy = layer.backward(dl_dy)
        return dl_dy










