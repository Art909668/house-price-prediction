from CNN.settings import settings
from CNN.my_functions import relu
from CNN.image import *

matrix = get_image(settings.image_path)
print(matrix)
matrix_size = matrix.shape
print(matrix_size)

def puling(input):

    out_h = (input.shape[1] - 2)// 2 + 1
    out_w = (input.shape[2] - 2) // 2 + 1

    output = np.zeros((input.shape[0], out_h, out_w))

    for h in range(out_h):
        for w in range(out_w):
            for d in range(input.shape[0]):
                h_start = h * 2
                w_start = w * 2
                h_end = h_start + 2
                w_end = w_start + 2
                output[d, h, w] = np.max(
                    input[d, h_start:h_end, w_start:w_end]
                )

    return output


def forward(kernels_number: int, stride: int, core_h: int, core_w: int, padding: int):
    padded_matrix = np.pad(matrix, ((0, 0), (padding, padding), (padding, padding)))

    _, H, W = padded_matrix.shape

    kernels = np.random.randn(
        kernels_number, matrix.shape[0],
        core_h, core_w
    )

    bias = np.random.randn(kernels_number)

    out_h = ((H - core_h) // stride + 1)
    out_w = ((W - core_w) // stride + 1)
    print(out_h, out_w)

    output = np.zeros((kernels_number, out_h, out_w))

    for h in range(out_h):
        for w in range(out_w):
            h_start = h * stride
            w_start = w * stride
            h_end = h_start + core_h
            w_end = w_start + core_w
            window = padded_matrix[:, h_start:h_end, w_start:w_end]
            for i in range(kernels_number):
                output[i, h, w] = np.sum(window * kernels[i])

    #это вариант от ии надо сравнить какой лучше мой или ии
    # output += bias[:, None, None]
    # output = relu(output)
    # output = puling(output)

    output = puling(output)
    output += bias[:, None, None]
    output = relu(output)
    return output

print(forward(8, 1, 3, 3, 1))

