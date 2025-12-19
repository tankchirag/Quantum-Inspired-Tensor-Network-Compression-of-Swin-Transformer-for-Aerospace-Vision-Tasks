import torch
import torch.nn as nn
import tensorly as tl
from tensorly.decomposition import tensor_train

tl.set_backend("pytorch")


def factor_int(n):
    """
    Factor integer n into two factors as close as possible
    """
    a = int(n ** 0.5)
    while n % a != 0:
        a -= 1
    b = n // a
    return a, b


class TTLinear(nn.Module):
    """
    Tensor Train compressed Linear layer
    """

    def __init__(self, in_features, out_features, tt_rank=8):
        super().__init__()

        self.in_features = in_features
        self.out_features = out_features
        self.tt_rank = tt_rank

        # Factor input/output into two factors each
        self.in_shape = factor_int(in_features)
        self.out_shape = factor_int(out_features)

        # Initialize full weight then decompose
        weight = torch.randn(out_features, in_features) * 0.02

        tt_cores = tensor_train(
            weight.reshape(*self.out_shape, *self.in_shape),
            rank=tt_rank
        )

        self.cores = nn.ParameterList([nn.Parameter(core) for core in tt_cores])
        self.bias = nn.Parameter(torch.zeros(out_features))

    def forward(self, x):
        # x: [B, in_features]
        weight_tt = tl.tt_to_tensor(self.cores)
        weight_tt = weight_tt.reshape(self.out_features, self.in_features)
        return torch.matmul(x, weight_tt.T) + self.bias
