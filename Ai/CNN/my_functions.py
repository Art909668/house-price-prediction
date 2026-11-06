import numpy as np


def relu(x):
    return np.maximum(0.01 * x, x)

def relu_derivative(y):
    return np.where(y > 0, 1.0, 0.01)