"""Original KAN and dual-head MLP, with controlled ablation alternatives."""
import math
from typing import Iterable, Tuple
import torch
from torch import nn
import torch.nn.functional as F

class KANLinear(nn.Module):
    def __init__(
        self,
        in_features: int,
        out_features: int,
        grid_size: int = 5,
        spline_order: int = 3,
        scale_noise: float = 0.1,
    ) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.grid_size = grid_size
        self.spline_order = spline_order
        self.scale_noise = scale_noise
        self.base_weight = nn.Parameter(torch.empty(out_features, in_features))
        self.spline_weight = nn.Parameter(
            torch.empty(out_features, in_features, grid_size + spline_order)
        )
        self.spline_scaler = nn.Parameter(torch.empty(out_features, in_features))
        grid_range = (-1.0, 1.0)
        step = (grid_range[1] - grid_range[0]) / grid_size
        grid = (
            torch.arange(-spline_order, grid_size + spline_order + 1) * step
            + grid_range[0]
        ).expand(in_features, -1).contiguous()
        self.register_buffer("grid", grid)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.kaiming_uniform_(self.base_weight, a=math.sqrt(5))
        nn.init.kaiming_uniform_(self.spline_scaler, a=math.sqrt(5))
        with torch.no_grad():
            noise = (
                torch.rand(
                    self.grid_size + 1, self.in_features, self.out_features
                )
                - 0.5
            ) * self.scale_noise / self.grid_size
            x_eval = self.grid.T[self.spline_order : -self.spline_order]
            self.spline_weight.copy_(self.curve2coeff(x_eval, noise))

    def b_splines(self, x: torch.Tensor) -> torch.Tensor:
        grid = self.grid
        x = x.unsqueeze(-1)
        bases = ((x >= grid[:, :-1]) & (x < grid[:, 1:])).to(x.dtype)
        for order in range(1, self.spline_order + 1):
            bases = (
                (x - grid[:, : -(order + 1)])
                / (grid[:, order:-1] - grid[:, : -(order + 1)])
                * bases[:, :, :-1]
                + (grid[:, order + 1 :] - x)
                / (grid[:, order + 1 :] - grid[:, 1:-order])
                * bases[:, :, 1:]
            )
        return bases.contiguous()

    def curve2coeff(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        matrix_a = self.b_splines(x).transpose(0, 1)
        matrix_b = y.transpose(0, 1)
        solution = torch.linalg.lstsq(matrix_a, matrix_b).solution
        return solution.permute(2, 0, 1).contiguous()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base = F.linear(F.silu(x), self.base_weight)
        scaled = self.spline_weight * self.spline_scaler.unsqueeze(-1)
        spline = F.linear(
            self.b_splines(x).reshape(x.size(0), -1),
            scaled.reshape(self.out_features, -1),
        )
        return base + spline


class TeacherKAN(nn.Module):
    def __init__(self, layer_sizes: Iterable[int]) -> None:
        super().__init__()
        sizes = list(layer_sizes)
        self.layers = nn.ModuleList(
            KANLinear(in_size, out_size)
            for in_size, out_size in zip(sizes[:-1], sizes[1:])
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            x = layer(x)
        return x


class DualHeadStudent(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, num_gen: int, hours: int):
        super().__init__()
        self.num_gen = num_gen
        self.hours = hours
        output_dim = num_gen * hours
        self.backbone = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
        )
        self.status_head = nn.Linear(hidden_dim, output_dim)
        self.dispatch_head = nn.Linear(hidden_dim, output_dim)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        features = self.backbone(x)
        return self.status_head(features), self.dispatch_head(features)


class TeacherMLP(nn.Module):
    def __init__(self, sizes):
        super().__init__()
        layers=[]
        for i,(a,b) in enumerate(zip(sizes[:-1],sizes[1:])):
            layers.append(nn.Linear(a,b))
            if i < len(sizes)-2: layers.append(nn.ReLU())
        self.layers=nn.Sequential(*layers)
    def forward(self,x): return self.layers(x)

class SingleHeadStudent(nn.Module):
    def __init__(self, input_dim, hidden_dim, num_gen, hours):
        super().__init__()
        original=DualHeadStudent(input_dim,hidden_dim,num_gen,hours)
        self.backbone=original.backbone
        self.status_head=original.status_head
    def forward(self,x): return self.status_head(self.backbone(x)), None
