from Ai.CNN.settings import settings
from Ai.CNN.Conv2D import Conv2D
from Ai.CNN.image import *


matrix = get_image(settings.image_path)
print(matrix)
matrix_size = matrix.shape
print(matrix_size)

conv2d = Conv2D(1, 8, 1, 3, 3, 1)

print(conv2d.forward(matrix))

