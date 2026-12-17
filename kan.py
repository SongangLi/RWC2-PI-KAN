"""RBF-KAN vessel subnetworks for pulmonary artery pressure reconstruction."""

import torch
from torch import nn


class RBFKANLayer(nn.Module):
    """SiLU and Gaussian RBF branches with a shared affine input transform."""

    def __init__(self, in_features, out_features, grid_size=8,
                 grid_range=(-1.0, 1.0), precision=torch.float32):
        super().__init__()
        if grid_size < 2 or grid_range[0] >= grid_range[1]:
            raise ValueError("The grid requires at least two distinct centers.")

        self.input_scale = nn.Parameter(torch.ones(in_features, dtype=precision))
        self.input_bias = nn.Parameter(torch.zeros(in_features, dtype=precision))
        self.base_weight = nn.Parameter(
            torch.empty(out_features, in_features, dtype=precision)
        )
        self.spline_weight = nn.Parameter(
            torch.empty(out_features, in_features, grid_size, dtype=precision)
        )
        grid = torch.linspace(grid_range[0], grid_range[1], grid_size, dtype=precision)
        self.register_buffer("grid", grid)
        self.denominator = (grid_range[1] - grid_range[0]) / (grid_size - 1)

        self.base_scale_param = nn.Parameter(torch.tensor(0.5, dtype=precision))
        self.spline_scale_param = nn.Parameter(torch.tensor(0.5, dtype=precision))
        self.silu = nn.SiLU()
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.ones_(self.input_scale)
        nn.init.zeros_(self.input_bias)
        nn.init.xavier_uniform_(self.base_weight)
        nn.init.xavier_uniform_(self.spline_weight.flatten(1))
        nn.init.constant_(self.base_scale_param, 0.5)
        nn.init.constant_(self.spline_scale_param, 0.5)

    def forward(self, x):
        z = x * self.input_scale + self.input_bias
        base = nn.functional.linear(self.silu(z), self.base_weight)
        distances = (z.unsqueeze(-1) - self.grid) / self.denominator
        basis = torch.exp(-0.5 * distances ** 2)
        rbf = torch.einsum("bik,oik->bo", basis, self.spline_weight)
        return self.base_scale_param.sigmoid() * base + self.spline_scale_param.sigmoid() * rbf


class KAN_Vessel(nn.Module):
    """Map normalized position and time to dimensionless area, velocity and pressure."""

    def __init__(self, kan_layers_config=(2, 32, 32, 32, 32, 3),
                 precision=torch.float32, grid_size=8, grid_range=(-1.0, 1.0)):
        super().__init__()
        self.kan_layers = nn.ModuleList(
            RBFKANLayer(width_in, width_out, grid_size, grid_range, precision)
            for width_in, width_out in zip(kan_layers_config, kan_layers_config[1:])
        )

    def forward(self, x, t):
        h = torch.cat((x, t), dim=1)
        for layer in self.kan_layers:
            h = layer(h)
        return torch.exp(h[:, 0:1]), h[:, 1:2], h[:, 2:3]


def make_vessel():
    """Create one independently parameterized vessel subnetwork."""
    return KAN_Vessel()


def make_vessels():
    """Return independent subnetworks in MPA, LPA and RPA order."""
    return nn.ModuleList(make_vessel() for _ in range(3))
