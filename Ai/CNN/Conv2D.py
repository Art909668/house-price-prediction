from Ai.perceptron.AI import *
from Ai.CNN.my_functions import relu
from Ai.CNN.image import *


class Conv2D:

    def __init__(self, input_channels, kernels_number, stride, core_h, core_w, padding, pool_size):
        self.relu_input = None
        self.padded_matrix = None
        self.output_shape = None
        self.pool_size = pool_size
        self.kernels_number = kernels_number
        self.pooling_mask = None
        self.d_bias = None
        self.stride = stride
        self.core_h = core_h
        self.core_w = core_w
        self.padding = padding
        self.input_matrix = None
        self.d_kernels = None

        self.input_channels = input_channels
        self.kernels = np.random.randn(
            self.kernels_number, input_channels,
            self.core_h, self.core_w
        )
        self.lr = 0.01
        self.bias = np.random.randn(self.kernels_number)

    def pooling(self, input_matrix, pool_size=2, stride=2):

        self.pooling_mask = np.zeros_like(
            input_matrix,
            dtype=bool
        )

        out_h = (input_matrix.shape[1] - pool_size) // stride + 1
        out_w = (input_matrix.shape[2] - pool_size) // stride + 1

        output = np.zeros((input_matrix.shape[0], out_h, out_w))

        for h in range(out_h):
            for w in range(out_w):
                for d in range(input_matrix.shape[0]):
                    h_start = h * stride
                    w_start = w * stride
                    h_end = h_start + pool_size
                    w_end = w_start + pool_size
                    window = input_matrix[d, h_start:h_end, w_start:w_end]
                    max_index = np.unravel_index(
                        np.argmax(window),
                        window.shape
                    )

                    self.pooling_mask[
                        d,
                        h_start + max_index[0],
                        w_start + max_index[1]
                    ] = True

                    output[d, h, w] = np.max(
                        input_matrix[d, h_start:h_end, w_start:w_end]
                    )

        return output

    def forward(self, matrix):

        self.input_matrix = matrix

        self.padded_matrix = np.pad(matrix, ((0, 0), (self.padding, self.padding), (self.padding, self.padding)))

        _, H, W = self.padded_matrix.shape

        out_h = ((H - self.core_h) // self.stride + 1)
        out_w = ((W - self.core_w) // self.stride + 1)

        output = np.zeros((self.kernels_number, out_h, out_w))

        for h in range(out_h):
            for w in range(out_w):
                h_start = h * self.stride
                w_start = w * self.stride
                h_end = h_start + self.core_h
                w_end = w_start + self.core_w
                window = self.padded_matrix[:, h_start:h_end, w_start:w_end]
                for i in range(self.kernels_number):
                    output[i, h, w] = np.sum(window * self.kernels[i])

        output += self.bias[:, None, None]
        self.relu_input = output.copy()
        output = relu(output)
        output = self.pooling(output, pool_size=self.pool_size, stride=self.pool_size)
        self.output_shape = output.shape
        return output

    def pooling_backward(self, d_out):
        delta = np.zeros_like(self.pooling_mask, dtype=float)

        for d in range(self.kernels_number):
            for h in range(d_out.shape[1]):
                for w in range(d_out.shape[2]):
                    start_h = h * self.pool_size
                    end_h = start_h + self.pool_size
                    start_w = w * self.pool_size
                    end_w = start_w + self.pool_size
                    window = self.pooling_mask[d, start_h:end_h, start_w:end_w]
                    delta[d, start_h:end_h, start_w:end_w] = window * d_out[d, h, w]
        return delta

    @staticmethod
    def flatten(output):
        return output.reshape(-1)

    def reshape(self, vector):
        return vector.reshape(self.output_shape)


    def backward_dense(self, d_out, update=False):

        # Pooling Backward
        d_pool = self.pooling_backward(d_out)

        # ReLU Backward
        d_conv = d_pool * (self.relu_input > 0)

        d_kernels = np.zeros_like(self.kernels, dtype=float)
        d_bias = np.sum(d_conv, axis=(1, 2))
        d_padded = np.zeros_like(self.padded_matrix, dtype=float)

        _, out_h, out_w = d_conv.shape

        # Перебираем ВСЕ позиции
        for h in range(out_h):
            for w in range(out_w):

                h_start = h * self.stride
                w_start = w * self.stride

                h_end = h_start + self.core_h
                w_end = w_start + self.core_w

                window = self.padded_matrix[
                    :, h_start:h_end, w_start:w_end
                ]

                for k in range(self.kernels_number):
                    grad = d_conv[k, h, w]

                    d_kernels[k] += grad * window

                    d_padded[
                        :, h_start:h_end, w_start:w_end
                    ] += grad * self.kernels[k]

        # Убираем Padding
        if self.padding > 0:
            p = self.padding
            d_input = d_padded[:, p:-p, p:-p]
        else:
            d_input = d_padded

        self.d_kernels = d_kernels
        self.d_bias = d_bias

        if update:
            self.kernels -= self.lr * d_kernels
            self.bias -= self.lr * d_bias

        return d_input

    def backward_sparse(self, d_out, update=False):

        # Pooling Backward
        d_pool = self.pooling_backward(d_out)

        # ReLU Backward
        d_conv = d_pool * (self.relu_input > 0)

        d_kernels = np.zeros_like(self.kernels, dtype=float)
        d_bias = np.sum(d_conv, axis=(1, 2))
        d_padded = np.zeros_like(self.padded_matrix, dtype=float)

        # Находим координаты ненулевых градиентов
        indices = np.nonzero(d_conv)

        # Перебираем только ненулевые позиции
        for k, h, w in zip(*indices):
            grad = d_conv[k, h, w]

            h_start = h * self.stride
            w_start = w * self.stride

            h_end = h_start + self.core_h
            w_end = w_start + self.core_w

            window = self.padded_matrix[
                :, h_start:h_end, w_start:w_end
            ]

            d_kernels[k] += grad * window

            d_padded[
                :, h_start:h_end, w_start:w_end
            ] += grad * self.kernels[k]

        # Убираем Padding
        if self.padding > 0:
            p = self.padding
            d_input = d_padded[:, p:-p, p:-p]
        else:
            d_input = d_padded

        self.d_kernels = d_kernels
        self.d_bias = d_bias

        if update:
            self.kernels -= self.lr * d_kernels
            self.bias -= self.lr * d_bias

        return d_input

    # def backward(self, d_out):
    #     d_pool = self.pooling_backward(d_out)
    #     d_conv = d_pool * relu_derivative(self.relu_input)
    #
    #     d_bias = np.sum(d_conv, axis=(1, 2))
    #     d_kernels = np.zeros_like(self.kernels, dtype=float)
    #     d_padded = np.zeros_like(
    #         self.padded_matrix,
    #         dtype=float
    #     )
    #
    #     self.bias -= self.lr * d_bias
    #
    #     _, out_h, out_w = d_conv.shape
    #
    #     for h in range(out_h):
    #         for w in range(out_w):
    #
    #             h_start = h * self.stride
    #             w_start = w * self.stride
    #
    #             h_end = h_start + self.core_h
    #             w_end = w_start + self.core_w
    #
    #             window = self.padded_matrix[
    #                 :, h_start:h_end, w_start:w_end
    #             ]
    #
    #             for k in range(self.kernels_number):
    #                 grad = d_conv[k, h, w]
    #
    #                 # Градиент по фильтру
    #                 d_kernels[k] += grad * window
    #
    #                 # Градиент по входному изображению
    #                 d_padded[
    #                     :, h_start:h_end, w_start:w_end
    #                 ] += grad * self.kernels[k]
    #


import numpy as np
import time
import statistics

rng = np.random.default_rng(42)

conv = Conv2D(
    input_channels=3,
    kernels_number=16,
    stride=1,
    core_h=3,
    core_w=3,
    padding=1,
    pool_size=2
)

image = rng.normal(size=(3, 128, 128))

output = conv.forward(image)
d_out = rng.normal(size=output.shape)

# Проверяем dense
dx_dense = conv.backward_dense(d_out)
dk_dense = conv.d_kernels.copy()
db_dense = conv.d_bias.copy()

# Проверяем sparse
dx_sparse = conv.backward_sparse(d_out)
dk_sparse = conv.d_kernels.copy()
db_sparse = conv.d_bias.copy()

# Проверяем совпадение
np.testing.assert_allclose(
    dx_dense, dx_sparse, rtol=1e-6, atol=1e-8
)

np.testing.assert_allclose(
    dk_dense, dk_sparse, rtol=1e-6, atol=1e-8
)

np.testing.assert_allclose(
    db_dense, db_sparse, rtol=1e-6, atol=1e-8
)

print("Градиенты совпадают!")

# Измеряем разреженность
d_pool = conv.pooling_backward(d_out)
d_conv = d_pool * (conv.relu_input > 0)

print(
    "Ненулевых градиентов:",
    np.count_nonzero(d_conv),
    "/",
    d_conv.size
)

# Benchmark
def benchmark(fn, repeats=10):
    times = []

    fn()  # Прогрев

    for _ in range(repeats):
        start = time.perf_counter()
        fn()
        times.append(time.perf_counter() - start)

    return statistics.median(times)


dense_time = benchmark(
    lambda: conv.backward_dense(d_out)
)

sparse_time = benchmark(
    lambda: conv.backward_sparse(d_out)
)

print(f"Dense:  {dense_time * 1000:.3f} ms")
print(f"Sparse: {sparse_time * 1000:.3f} ms")
print(f"Speedup: {dense_time / sparse_time:.2f}x")















