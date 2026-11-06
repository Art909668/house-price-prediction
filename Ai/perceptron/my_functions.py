import numpy as np

def loss_function(output, target):
    return (target - output) ** 2

def loss_function_derivative(output, target):
    return -2 * (target - output)

# def sigmoid(x):
#     return 1 / (1 + np.exp(-x))
#
# def sigmoid_derivative(y):
#     return y * (1 - y)

def relu(x):
    return np.maximum(0.01 * x, x)

def relu_derivative(y):
    return np.where(y > 0, 1.0, 0.01)


