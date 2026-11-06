from Ai.CNN.my_functions import relu
from Ai.CNN.image import *

class Conv2D:

    def __init__(self, input_channels, kernels_number, stride, core_h, core_w, padding, pool_size):
        self.relu_input = None
        self.pool_size = pool_size
        self.kernels_number = kernels_number
        self.pooling_mask = None
        self.stride = stride
        self.core_h = core_h
        self.core_w = core_w
        self.padding = padding
        self.input_matrix = None
        self.input_channels = input_channels
        self.kernels = np.random.randn(
            self.kernels_number, input_channels,
            self.core_h, self.core_w
        )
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

        padded_matrix = np.pad(matrix, ((0, 0), (self.padding, self.padding), (self.padding, self.padding)))

        _, H, W = padded_matrix.shape

        out_h = ((H - self.core_h) // self.stride + 1)
        out_w = ((W - self.core_w) // self.stride + 1)
        print(out_h, out_w)

        output = np.zeros((self.kernels_number, out_h, out_w))

        for h in range(out_h):
            for w in range(out_w):
                h_start = h * self.stride
                w_start = w * self.stride
                h_end = h_start + self.core_h
                w_end = w_start + self.core_w
                window = padded_matrix[:, h_start:h_end, w_start:w_end]
                for i in range(self.kernels_number):
                    output[i, h, w] = np.sum(window * self.kernels[i])

        output += self.bias[:, None, None]
        self.relu_input = output.copy()
        output = relu(output)
        output = self.pooling(output)
        return output

    def pooling_backward(self, d_out):
        delta = np.zeros_like(self.pooling_mask, dtype=float)

        for d in range(self.kernels_number):
            for h in range(d_out.shape[1]):
                for w in range(d_out.shape[2]):
                    start_h = h * self.stride
                    end_h = start_h + self.pool_size
                    start_w = w * self.stride
                    end_w = start_w + self.pool_size
                    window = self.pooling_mask[d, start_h:end_h, start_w:end_w]
                    delta[d, start_h:end_h, start_w:end_w] = window * d_out[d, h, w]
        return delta

    def backward(self, d_out):
        pass

    def flatten(self, output):
        return output.reshape(-1)




























