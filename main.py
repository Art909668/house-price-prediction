import torch
import numpy as np

t = torch.empty(2, 3, 3)
print(t)
print(t.shape)
print(t.type())

np_m = np.array([1, 2, 3])

np_from_t = torch.from_numpy(np_m)
print(np_from_t)


