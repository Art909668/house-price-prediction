from Ai.perceptron.my_functions import *
import numpy as np

class DenseLayer:

    def __init__(self, in_vector_size, neuron_number):
        self.in_vector_size = in_vector_size
        self.neuron_number = neuron_number
        self.bias = np.random.randn(self.neuron_number)
        self.weights = np.random.randn(in_vector_size, self.neuron_number)
        self.learning_rate = 0.001
        self.neuron_total_relu = None
        self.neuron_total = None
        self.inputs = None

    def forward(self, inputs):
        self.inputs = inputs
        self.neuron_total = np.dot(inputs, self.weights) + self.bias
        self.neuron_total_relu = relu(self.neuron_total)
        return self.neuron_total, self.neuron_total_relu

    def backward(self, dl_dy):

        if dl_dy.ndim == 1:
            dl_dy = dl_dy.reshape(-1, 1)

        delta = dl_dy * relu_derivative(self.neuron_total_relu)
        #print('delta', delta)Re
        dl_dx = np.dot(delta, self.weights.T)
        #print('dl_dx', dl_dx)
        #print('self.weights', self.weights)
        self.weights -= self.learning_rate * np.dot(self.inputs.T, delta)
        self.bias -= self.learning_rate * np.sum(delta)
        return dl_dx

class NeuralNetwork:

    def __init__(self):
        self.layers = []

    def add(self, layer):
        self.layers.append(layer)

    def forward(self, inputs):
        out = inputs
        #print("out = ", out)
        for layer in self.layers:
            _, out = layer.forward(out)
        return out

    def backward(self, loss_grad):
        dl_dy = loss_grad
        #print('dl_dy', dl_dy)
        for layer in reversed(self.layers):
            dl_dy = layer.backward(dl_dy)
        return dl_dy










