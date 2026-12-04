from Ai.CNN.Conv2D import *
from Ai.CNN.settings import settings
from Ai.CNN.image import *
from Ai.perceptron.AI import *

matrix = get_image(settings.image_path)

print(matrix.shape)

conv2d_1 = Conv2D(1, 8, 1, 3, 3, 1, 2)
matrix_1 = conv2d_1.forward(matrix)
print(matrix_1.shape)

conv2d_2 = Conv2D(8, 16, 1, 3, 3, 1, 2)
matrix_2 = conv2d_2.forward(matrix_1)
print(matrix_2.shape)

conv2d_3 = Conv2D(16, 32, 1, 3, 3, 1, 2)
matrix_3 = conv2d_3.forward(matrix_2)
print(matrix_3.shape)

conv2d_4 = Conv2D(32, 32, 1, 3, 3, 1, 2)
matrix_4 = conv2d_4.forward(matrix_3)
print(matrix_4.shape)

conv2d_5 = Conv2D(32, 32, 1, 3, 3, 1, 2)
matrix_5 = conv2d_5.forward(matrix_4)
print(matrix_5.shape)

nn = NeuralNetwork()
nn.add(DenseLayer(5408, 16, 'relu'))
nn.add(DenseLayer(16, 8, 'relu'))
nn.add(DenseLayer(8, 2, 'sigmoid'))

prediction = nn.forward(flatten(matrix_5))

print(prediction)