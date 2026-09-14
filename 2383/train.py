

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset



def setup_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def safe_torch_load(path: Path, device: torch.device):
    try:
        return torch.load(path, map_location=device, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=device)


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


def save_checkpoint(
    path: Path,
    model: nn.Module,
    cfg: Config,
    data: Hourly2383Data,
    epoch: int,
    loss: float,
) -> None:
    torch.save(
        {
            "model_state": model.state_dict(),
            "epoch": epoch,
            "loss": loss,
            "num_generators": data.num_gen,
            "hours": cfg.hours,
            "x_mean": data.x_mean,
            "x_std": data.x_std,
        },
        path,
    )


def load_model_checkpoint(
    path: Path, model: nn.Module, device: torch.device, data: Hourly2383Data
) -> Dict:
    checkpoint = safe_torch_load(path, device)
    if checkpoint.get("num_generators") != data.num_gen:
        raise ValueError(f"Checkpoint generator count mismatch: {path}")
    if checkpoint.get("hours") != data.cfg.hours:
        raise ValueError(f"Checkpoint time dimension mismatch: {path}")
    model.load_state_dict(checkpoint["model_state"])
    return checkpoint


def matlab_aligned_rows(values: np.ndarray) -> np.ndarray:
    return values.transpose(0, 2, 1).reshape(values.shape[0], -1)


def prediction_columns(num_gen: int, hours: int) -> List[str]:
    return [
        f"Gen{gen_index + 1}_h{hour + 1}"
        for hour in range(hours)
        for gen_index in range(num_gen)
    ]


@dataclass
class Config:
    data_dir: Path
    output_dir: Path
    train_days: int = 292
    hours: int = 24
    expected_generators: int = 327
    seed: int = 2026
    batch_size: int = 8
    num_workers: int = 0
    teacher_hidden: Tuple[int, int] = (128, 128)
    teacher_epochs: int = 100
    teacher_lr: float = 1.0e-3
    teacher_warmup_epochs: int = 50
    student_hidden: int = 256
    student_epochs: int = 100
    student_lr: float = 2.0e-3
    student_warmup_epochs: int = 8
    student_physics_ramp_epochs: int = 25
    kd_alpha: float = 0.5
    kd_temperature: float = 2.0
    physics_temperature_u: float = 2.0
    physics_temperature_alpha: float = 2.0
    decision_threshold: float = 0.5
    reserve_margin: float = 1.05
    max_grad_norm: float = 1.0
    force_retrain_teacher: bool = False
    force_retrain_student: bool = False
    evaluate_only: bool = False
    smoke_test: bool = False


def parse_args() -> Config:
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(
        description="Final NTKAN training workflow for Polish-2383 hourly status"
    )
    parser.add_argument("--data-dir", type=Path, default=root / "data")
    parser.add_argument(
        "--output-dir", type=Path,
        default=root / "output",
    )
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--teacher-epochs", type=int, default=100)
    parser.add_argument("--student-epochs", type=int, default=100)
    parser.add_argument("--force-retrain-teacher", action="store_true")
    parser.add_argument("--force-retrain-student", action="store_true")
    parser.add_argument("--evaluate-only", action="store_true")
    parser.add_argument("--smoke-test", action="store_true")
    a = parser.parse_args()
    return Config(
        data_dir=a.data_dir.resolve(), output_dir=a.output_dir.resolve(),
        batch_size=a.batch_size, teacher_epochs=a.teacher_epochs,
        student_epochs=a.student_epochs,
        force_retrain_teacher=a.force_retrain_teacher,
        force_retrain_student=a.force_retrain_student,
        evaluate_only=a.evaluate_only, smoke_test=a.smoke_test,
    )


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


class Hourly2383Data:
    required_files = ("gen.csv", "price.csv", "total_load_24.csv", "state.csv")

    def __init__(self, cfg: Config) -> None:
        self.cfg = cfg
        missing_files = [name for name in self.required_files if not (cfg.data_dir / name).is_file()]
        if missing_files:
            raise FileNotFoundError(f"Missing dataset files: {missing_files}")
        self.source_paths = sorted(path for path in cfg.data_dir.iterdir() if path.is_file())
        self.source_hashes = {path.name: sha256(path) for path in self.source_paths}
        self.gen = pd.read_csv(cfg.data_dir / "gen.csv")
        self.price = pd.read_csv(cfg.data_dir / "price.csv")
        required = {"pmin", "pmax", "rup", "rdown", "tgoff", "tgon"}
        missing = required - set(self.gen.columns)
        if missing:
            raise ValueError(f"gen.csv missing columns: {sorted(missing)}")
        self.num_gen = len(self.gen)
        if self.num_gen != cfg.expected_generators:
            raise ValueError(f"Expected {cfg.expected_generators} generators, found {self.num_gen}")

        self.Pmin = torch.tensor(self.gen.pmin.to_numpy(), dtype=torch.float32)
        self.Pmax = torch.tensor(self.gen.pmax.to_numpy(), dtype=torch.float32)
        self.RampUp = torch.tensor(self.gen.rup.to_numpy(), dtype=torch.float32)
        self.RampDown = torch.tensor(self.gen.rdown.to_numpy(), dtype=torch.float32)
        self.StartRamp = torch.maximum(self.Pmin, self.RampUp)
        self.ShutRamp = torch.maximum(self.Pmin, self.RampDown)
        self.min_up = torch.tensor(np.maximum(1, np.rint(self.gen.tgon)).astype(np.int64))
        self.min_down = torch.tensor(np.maximum(1, np.rint(self.gen.tgoff)).astype(np.int64))

        load = pd.read_csv(cfg.data_dir / "total_load_24.csv").to_numpy(dtype=np.float32)
        state = pd.read_csv(cfg.data_dir / "state.csv").to_numpy(dtype=np.float32)
        days = load.shape[1]
        if load.shape != (cfg.hours, days):
            raise ValueError(f"Unexpected load shape: {load.shape}")
        if state.shape != (self.num_gen * cfg.hours, days):
            raise ValueError(f"Unexpected state shape: {state.shape}")
        if days <= cfg.train_days:
            raise ValueError("train_days leaves no test samples")
        if not np.isfinite(load).all() or not np.isfinite(state).all():
            raise ValueError("load/state contains NaN or Inf")
        if not np.isin(state, (0.0, 1.0)).all():
            raise ValueError("state.csv must contain only 0 and 1")

        self.loads = load.T.copy()
        self.states_3d = state.T.reshape(days, cfg.hours, self.num_gen).transpose(0, 2, 1).copy()
        self.states = self.states_3d.reshape(days, -1)
        train_load = self.loads[:cfg.train_days]
        self.x_mean = train_load.mean(axis=0, keepdims=True)
        self.x_std = train_load.std(axis=0, keepdims=True)
        self.x_std[self.x_std < 1.0e-6] = 1.0
        normalized = (self.loads - self.x_mean) / self.x_std
        packed = TensorDataset(
            torch.tensor(normalized, dtype=torch.float32),
            torch.tensor(self.states, dtype=torch.float32),
            torch.tensor(self.loads, dtype=torch.float32),
        )
        self.train_dataset = TensorDataset(*(v[:cfg.train_days] for v in packed.tensors))
        self.test_dataset = TensorDataset(*(v[cfg.train_days:] for v in packed.tensors))

    def check_sources_unchanged(self) -> None:
        current = {path.name: sha256(path) for path in self.source_paths}
        changed = [name for name in self.source_hashes if current.get(name) != self.source_hashes[name]]
        if changed:
            raise RuntimeError(f"Dataset source files changed during this run: {changed}")

    def summary(self) -> Dict[str, float]:
        return {
            "days": float(len(self.loads)), "train_days": float(self.cfg.train_days),
            "test_days": float(len(self.loads) - self.cfg.train_days),
            "generators": float(self.num_gen),
            "training_on_rate": float(self.states[:self.cfg.train_days].mean()),
        }


class BinaryKnowledgeDistillationLoss(nn.Module):

    def __init__(self, alpha: float = 0.5, temperature: float = 2.0) -> None:
        super().__init__()
        self.alpha = alpha
        self.temperature = temperature

    def forward(self, student_logits, teacher_logits, true_state):
        hard = F.binary_cross_entropy(torch.sigmoid(student_logits), true_state)
        student_soft = torch.sigmoid(student_logits / self.temperature)
        teacher_soft = torch.sigmoid(teacher_logits / self.temperature)
        soft = F.mse_loss(student_soft, teacher_soft)
        return self.alpha * hard + (1.0 - self.alpha) * soft, hard, soft


def grouped_min_up_violation(u: torch.Tensor, min_up: torch.Tensor, smooth=None) -> torch.Tensor:

    batch, generators, hours = u.shape
    delta = torch.abs(u[:, :, 1:] - u[:, :, :-1])
    value = torch.zeros((), device=u.device)
    for duration in sorted(int(v) for v in torch.unique(min_up).tolist() if 1 < v <= hours - 1):
        mask = min_up == duration
        window = F.avg_pool1d(delta[:, mask, :], kernel_size=duration, stride=1) * duration
        excess = window - 1.0
        value = value + (smooth(excess) if smooth else F.relu(excess)).sum()
    return value / (batch * generators * hours)


class TeacherPhysics118(nn.Module):


    def __init__(self, data: Hourly2383Data, reserve_margin: float) -> None:
        super().__init__()
        self.g, self.h, self.reserve_margin = data.num_gen, data.cfg.hours, reserve_margin
        for name in ("Pmin", "Pmax", "RampUp", "min_up"):
            self.register_buffer(name, getattr(data, name).clone())

    def forward(self, probability: torch.Tensor, load: torch.Tensor) -> Dict[str, torch.Tensor]:
        u = probability.view(-1, self.g, self.h)
        norm = load + 1.0e-4
        max_cap = (u * self.Pmax.view(1, self.g, 1)).sum(1)
        min_cap = (u * self.Pmin.view(1, self.g, 1)).sum(1)
        ramp_cap = (u[:, :, :-1] * self.RampUp.view(1, self.g, 1)).sum(1)
        load_jump = load[:, 1:] - load[:, :-1]
        minup = grouped_min_up_violation(u, self.min_up)
        return {
            "shortage": (F.relu(self.reserve_margin * load - max_cap) / norm).square().mean(),
            "overgen": (F.relu(min_cap - load) / norm).square().mean(),
            "ramp": (F.relu(load_jump - ramp_cap) / norm[:, 1:]).square().mean(),
            "minup": minup.square(),
        }


class StudentPhysics118(nn.Module):


    def __init__(self, data: Hourly2383Data, reserve_margin: float, beta: float = 12.0) -> None:
        super().__init__()
        self.g, self.h, self.reserve_margin, self.beta = data.num_gen, data.cfg.hours, reserve_margin, beta
        for name in ("Pmin", "Pmax", "RampUp", "RampDown", "min_up"):
            self.register_buffer(name, getattr(data, name).clone())

    def positive(self, x: torch.Tensor) -> torch.Tensor:
        return F.softplus(self.beta * x) / self.beta

    def forward(self, status: torch.Tensor, fraction: torch.Tensor, load: torch.Tensor) -> Dict[str, torch.Tensor]:
        u = status.view(-1, self.g, self.h)
        alpha = fraction.view(-1, self.g, self.h)
        pmin = self.Pmin.view(1, self.g, 1)
        pmax = self.Pmax.view(1, self.g, 1)
        power = u * (pmin + alpha * (pmax - pmin))
        norm = load + 1.0e-4
        reserve_v = self.positive(self.reserve_margin * load - (u * pmax).sum(1)) / norm
        balance_error = (power.sum(1) - load) / norm

        previous, current = u[:, :, :-1], u[:, :, 1:]
        delta_power = power[:, :, 1:] - power[:, :, :-1]
        startup = torch.clamp(current - previous, 0.0, 1.0)
        shutdown = torch.clamp(previous - current, 0.0, 1.0)
                                                                   
        up_limit = self.RampUp.view(1, self.g, 1) * previous + pmin * startup
        down_limit = self.RampDown.view(1, self.g, 1) * previous + pmin * shutdown
        ramp_up = self.positive(delta_power - up_limit)
        ramp_down = self.positive(-delta_power - down_limit)
        minup = grouped_min_up_violation(u, self.min_up, self.positive)
        switch = self.positive(torch.abs(current - previous).sum(2) - 1.0)
        return {
            "reserve": reserve_v.square().mean(),
            "balance": 2.0 * balance_error.square().mean(),
            "ramp": 2.0 * (ramp_up.square() + ramp_down.square()).mean(),
            "minup": minup.square(),
            "switch": 0.5 * switch.square().mean(),
        }


class TeacherNTK:


    def __init__(self, device: torch.device, names: Iterable[str], alpha: float = 0.9):
        self.device, self.alpha = device, alpha
        self.weights = {name: torch.tensor(1.0, device=device) for name in names}

    @staticmethod
    def gradient(loss: torch.Tensor, parameter: torch.nn.Parameter):
        if float(loss.detach()) < 1.0e-6:
            return None
        grad = torch.autograd.grad(loss, parameter, retain_graph=True, allow_unused=True)[0]
        return None if grad is None else torch.abs(grad).max()

    def compute(self, task: torch.Tensor, losses: Dict[str, torch.Tensor], parameter):
        task_grad = self.gradient(task, parameter)
        if task_grad is None:
            task_grad = torch.tensor(1.0, device=self.device)
        for name, loss in losses.items():
            physical_grad = self.gradient(loss, parameter)
            if physical_grad is not None and physical_grad > 1.0e-8:
                candidate = task_grad / physical_grad
                with torch.no_grad():
                    self.weights[name] = (
                        self.alpha * self.weights[name]
                        + (1.0 - self.alpha) * candidate.detach()
                    )
        return {name: value.detach() for name, value in self.weights.items()}


class RobustStudentNTK:


    def __init__(self, device: torch.device, names: Iterable[str]):
        self.device, self.alpha, self.ema = device, 0.9, 0.95
        self.minimum, self.maximum, self.floor, self.eps = 5.0e-2, 5.0e2, 1.0e-10, 1.0e-12
        self.weights = {name: torch.tensor(1.0, device=device) for name in names}
        self.norms = {name: torch.tensor(1.0, device=device) for name in names}

    @staticmethod
    def grad_stat(loss: torch.Tensor, parameters: List[torch.nn.Parameter]):
        if not torch.isfinite(loss):
            return None
        grads = torch.autograd.grad(loss, parameters, retain_graph=True, allow_unused=True)
        values = [g.abs().mean() for g in grads if g is not None and torch.isfinite(g).all()]
        return torch.stack(values).mean() if values else None

    def compute(self, task: torch.Tensor, losses: Dict[str, torch.Tensor], parameters):
        for name, loss in losses.items():
            self.norms[name] = self.ema * self.norms[name] + (1.0 - self.ema) * loss.detach()
        task_grad = self.grad_stat(task, parameters)
        if task_grad is None or task_grad < self.floor:
            task_grad = torch.tensor(1.0, device=self.device)
        for name, loss in losses.items():
            physical_grad = self.grad_stat(loss / (self.norms[name] + self.eps), parameters)
            if physical_grad is None or physical_grad < self.floor:
                candidate = torch.clamp(self.weights[name] * 1.25, self.minimum, self.maximum)
            else:
                candidate = torch.clamp(task_grad / (physical_grad + self.eps), self.minimum, self.maximum)
            self.weights[name] = self.alpha * self.weights[name] + (1.0 - self.alpha) * candidate.detach()
        return {name: value.detach() for name, value in self.weights.items()}


def student_shared_parameters(model: nn.Module) -> List[torch.nn.Parameter]:
    values = [p for name, p in model.named_parameters() if name.startswith("backbone") and p.requires_grad and p.ndim >= 2]
    if not values:
        raise RuntimeError("No shared student backbone parameters found")
    return values


def final_teacher_parameter(model: nn.Module) -> torch.nn.Parameter:
    for parameter in reversed(list(model.parameters())):
        if parameter.requires_grad and parameter.ndim >= 2:
            return parameter
    raise RuntimeError("No teacher matrix parameter found")


def physics_schedule(epoch: int, warmup: int, ramp: int) -> float:
    if epoch < warmup:
        return 0.0
    return min(1.0, (epoch - warmup + 1) / max(1, ramp))


def mean(values: List[float]) -> float:
    return float(np.mean(values)) if values else 0.0


def print_epoch(prefix: str, epoch: int, epochs: int, row: Dict[str, float]) -> None:
    details = " | ".join(f"{k}={v:.6f}" for k, v in row.items() if k != "epoch")
    print(f"{prefix} epoch {epoch:03d}/{epochs} | {details}")


def train_teacher(cfg, data, model, device, path) -> List[Dict[str, float]]:
    if path.exists() and not cfg.force_retrain_teacher:
        checkpoint = load_model_checkpoint(path, model, device, data)
        print(f"Loaded 118-aligned Teacher: epoch={checkpoint['epoch']}, loss={checkpoint['loss']:.6f}")
        return []
    if cfg.evaluate_only:
        raise FileNotFoundError(f"Teacher checkpoint required: {path}")
    loader = DataLoader(data.train_dataset, batch_size=cfg.batch_size, shuffle=True, num_workers=cfg.num_workers)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.teacher_lr)
    physics = TeacherPhysics118(data, cfg.reserve_margin).to(device)
    ntk = TeacherNTK(device, ("shortage", "overgen", "ramp", "minup"))
    shared = final_teacher_parameter(model)
    logs, last_loss = [], float("nan")
    for epoch in range(cfg.teacher_epochs):
        model.train(); totals=[]; tasks=[]; physical_values={name: [] for name in ntk.weights}
        scale = 0.0 if epoch < cfg.teacher_warmup_epochs else 1.0
        started = time.perf_counter()
        for x, y, load in loader:
            x, y, load = x.to(device), y.to(device), load.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(x); probability = torch.sigmoid(logits)
            task = F.binary_cross_entropy(probability, y) + 0.1 * probability.mean()
            if scale:
                losses = physics(probability, load)
                weights = ntk.compute(task, losses, shared)
                total = task + sum(weights[name] * loss for name, loss in losses.items())
            else:
                losses = {name: torch.zeros((), device=device) for name in ntk.weights}
                total = task
            total.backward(); optimizer.step()
            totals.append(float(total.detach())); tasks.append(float(task.detach()))
            for name, loss in losses.items(): physical_values[name].append(float(loss.detach()))
        row = {"epoch": epoch + 1, "total": mean(totals), "task": mean(tasks)}
        row.update({name: mean(values) for name, values in physical_values.items()})
        row.update({"scale": scale, "seconds": time.perf_counter() - started})
        logs.append(row); last_loss = row["total"]
        print_epoch("Teacher", epoch + 1, cfg.teacher_epochs, row)
                                                                          
    save_checkpoint(path, model, cfg, data, cfg.teacher_epochs, last_loss)
    print(f"Saved final Teacher path: {path}")
    return logs


def train_student(cfg, data, teacher, student, device, path) -> List[Dict[str, float]]:
    if path.exists() and not cfg.force_retrain_student:
        checkpoint = load_model_checkpoint(path, student, device, data)
        print(f"Loaded 118-aligned Student: epoch={checkpoint['epoch']}, loss={checkpoint['loss']:.6f}")
        return []
    if cfg.evaluate_only:
        raise FileNotFoundError(f"Student checkpoint required: {path}")
    loader = DataLoader(data.train_dataset, batch_size=cfg.batch_size, shuffle=True, num_workers=cfg.num_workers)
    optimizer = torch.optim.Adam(student.parameters(), lr=cfg.student_lr)
    kd = BinaryKnowledgeDistillationLoss(cfg.kd_alpha, cfg.kd_temperature)
    physics = StudentPhysics118(data, cfg.reserve_margin).to(device)
    names = ("reserve", "balance", "ramp", "minup", "switch")
    ntk = RobustStudentNTK(device, names)
    shared = student_shared_parameters(student)
    teacher.eval()
    for parameter in teacher.parameters(): parameter.requires_grad_(False)
    logs, last_loss = [], float("nan")
    for epoch in range(cfg.student_epochs):
        student.train(); totals=[]; kds=[]; physical_values={name: [] for name in names}
        scale = physics_schedule(epoch, cfg.student_warmup_epochs, cfg.student_physics_ramp_epochs)
        started = time.perf_counter()
        for x, y, load in loader:
            x, y, load = x.to(device), y.to(device), load.to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.no_grad(): teacher_logits = teacher(x)
            status_logits, dispatch_logits = student(x)
            kd_loss, _, _ = kd(status_logits, teacher_logits, y)
            if scale:
                losses = physics(
                    torch.sigmoid(status_logits / cfg.physics_temperature_u),
                    torch.sigmoid(dispatch_logits / cfg.physics_temperature_alpha), load,
                )
                weights = ntk.compute(kd_loss, losses, shared)
                total = kd_loss + scale * sum(weights[name] * loss for name, loss in losses.items())
            else:
                losses = {name: torch.zeros((), device=device) for name in names}
                total = kd_loss
            total.backward()
            torch.nn.utils.clip_grad_norm_(student.parameters(), cfg.max_grad_norm)
            optimizer.step()
            totals.append(float(total.detach())); kds.append(float(kd_loss.detach()))
            for name, loss in losses.items(): physical_values[name].append(float(loss.detach()))
        row = {"epoch": epoch + 1, "total": mean(totals), "kd": mean(kds)}
        row.update({name: mean(values) for name, values in physical_values.items()})
        row.update({"scale": scale, "seconds": time.perf_counter() - started})
        logs.append(row); last_loss = row["total"]
        print_epoch("Student", epoch + 1, cfg.student_epochs, row)
                                                                                           
    save_checkpoint(path, student, cfg, data, cfg.student_epochs, last_loss)
    print(f"Saved final Student path: {path}")
    return logs


def transition_count(row: np.ndarray) -> int:
    return int(np.abs(np.diff(row)).sum())


def enforce_daily_switch_limit(schedule: np.ndarray) -> np.ndarray:
    fixed = schedule.copy().astype(np.int8)
    for g in range(len(fixed)):
        changes = np.flatnonzero(np.diff(fixed[g]) != 0)
        if len(changes) > 1:
            keep = changes[0]
            fixed[g, keep + 1:] = fixed[g, keep + 1]
    return fixed


def set_online(schedule: np.ndarray, generator: int, hour: int) -> np.ndarray:
    candidate = schedule.copy(); candidate[generator, hour:] = 1
    if transition_count(candidate[generator]) > 1: candidate[generator] = 1
    return candidate


def set_offline(schedule: np.ndarray, generator: int, hour: int) -> np.ndarray:
    candidate = schedule.copy(); candidate[generator, hour:] = 0
    if transition_count(candidate[generator]) > 1: candidate[generator] = 0
    return candidate


def switch_violations(schedule: np.ndarray) -> int:
    return sum(transition_count(row) > 1 for row in schedule)


def minimum_time_violations(
    schedule: np.ndarray, min_up: np.ndarray, min_down: np.ndarray
) -> Tuple[int, int]:

    up_violations = 0
    down_violations = 0
    generators, hours = schedule.shape
    for generator in range(generators):
        previous = 0                                                         
        for hour in range(hours):
            current = int(schedule[generator, hour])
            if current == 1 and previous == 0:
                end = min(hours, hour + int(min_up[generator]))
                up_violations += int(np.any(schedule[generator, hour:end] == 0))
            elif current == 0 and previous == 1:
                end = min(hours, hour + int(min_down[generator]))
                down_violations += int(np.any(schedule[generator, hour:end] == 1))
            previous = current
    return up_violations, down_violations


def enforce_minimum_times(
    schedule: np.ndarray, min_up: np.ndarray, min_down: np.ndarray
) -> np.ndarray:

    fixed = schedule.astype(np.int8, copy=True)
    generators, hours = fixed.shape
    for _ in range(2 * hours):
        before = fixed.copy()
        for generator in range(generators):
            previous = 0
            for hour in range(hours):
                current = int(fixed[generator, hour])
                if current == 1 and previous == 0:
                    end = min(hours, hour + int(min_up[generator]))
                    fixed[generator, hour:end] = 1
                elif current == 0 and previous == 1:
                    end = min(hours, hour + int(min_down[generator]))
                    fixed[generator, hour:end] = 0
                previous = int(fixed[generator, hour])
        if np.array_equal(before, fixed):
            break
    return fixed


def normalize_commitment(schedule: np.ndarray, data) -> np.ndarray:

    fixed = enforce_daily_switch_limit(schedule)
    fixed = enforce_minimum_times(fixed, data.min_up.numpy(), data.min_down.numpy())
    fixed = enforce_daily_switch_limit(fixed)
    fixed = enforce_minimum_times(fixed, data.min_up.numpy(), data.min_down.numpy())
    return fixed


def normalize_changed_generator(
    schedule: np.ndarray, generator: int, data
) -> np.ndarray:

    fixed = schedule.astype(np.int8, copy=True)
    fixed[generator:generator + 1] = enforce_minimum_times(
        fixed[generator:generator + 1],
        data.min_up.numpy()[generator:generator + 1],
        data.min_down.numpy()[generator:generator + 1],
    )
    return fixed


def safety_net_2383(schedule, load, data, reserve_margin=1.05, max_iter=20):
    
    load = np.asarray(load, dtype=np.float64)
    pmax = data.Pmax.numpy().astype(np.float64, copy=False)
    pmin = data.Pmin.numpy().astype(np.float64, copy=False)
    available = pmax > 1.0e-9
    required = reserve_margin * load
    hours = data.cfg.hours

    fixed = schedule.astype(np.int8, copy=True)
    fixed[~available, :] = 0
    fixed = normalize_commitment(fixed, data)
    fixed[~available, :] = 0

    if "b" in data.price.columns and len(data.price) == data.num_gen:
        marginal_cost = data.price.b.to_numpy(dtype=np.float64)
    else:
        marginal_cost = np.zeros(data.num_gen, dtype=np.float64)
    cheap = np.lexsort((-pmax, marginal_cost))
    expensive = cheap[::-1]

    def capacity(u):
        return np.sum(u * pmax[:, None], axis=0)

    def minimum_output(u):
        return np.sum(u * pmin[:, None], axis=0)

    def reserve_deficit(u):
        return np.maximum(required - capacity(u), 0.0)

    def over_generation(u):
        return np.maximum(minimum_output(u) - load, 0.0)

                                                                         
                                                                           
                                                                     
    max_steps = max(data.num_gen * 3, max_iter * data.num_gen)
    for _ in range(max_iter):
        changed = False

                                                                              
                                                                                
        for _step in range(max_steps):
            before_deficit = reserve_deficit(fixed)
            if np.max(before_deficit) <= 1.0e-6:
                break
            hour = int(np.argmax(before_deficit / np.maximum(required, 1.0)))
            before_total = float(np.sum(before_deficit))
            best = None
            best_score = None
            for g in cheap:
                g = int(g)
                if not available[g] or fixed[g, hour]:
                    continue
                candidate = normalize_changed_generator(
                    set_online(fixed, g, hour), g, data
                )
                candidate[~available, :] = 0
                after_deficit = reserve_deficit(candidate)
                improvement = before_total - float(np.sum(after_deficit))
                if improvement <= 1.0e-6:
                    continue
                over = over_generation(candidate)
                changed_bits = int(np.abs(candidate - fixed).sum())
                                                                       
                                                                            
                                      
                score = (
                    int(np.count_nonzero(over > 1.0e-6)),
                    float(np.sum(over)),
                    float(np.sum(after_deficit)),
                    changed_bits,
                    float(marginal_cost[g]),
                    -float(pmax[g]),
                )
                if best_score is None or score < best_score:
                    best, best_score = candidate, score
            if best is None:
                break
            fixed = best
            changed = True

                                                                            
                                                                              
                                                                          
        for _step in range(max_steps):
            before_over = over_generation(fixed)
            if np.max(before_over) <= 1.0e-6:
                break
            hour = int(np.argmax(before_over))
            before_total = float(np.sum(before_over))
            best = None
            best_score = None
            for g in expensive:
                g = int(g)
                if not fixed[g, hour]:
                    continue
                candidate = normalize_changed_generator(
                    set_offline(fixed, g, hour), g, data
                )
                candidate[~available, :] = 0
                if np.max(reserve_deficit(candidate)) > 1.0e-6:
                    continue
                after_over = over_generation(candidate)
                improvement = before_total - float(np.sum(after_over))
                if improvement <= 1.0e-6:
                    continue
                score = (
                    float(np.sum(after_over)),
                    int(np.abs(candidate - fixed).sum()),
                    -float(marginal_cost[g]),
                )
                if best_score is None or score < best_score:
                    best, best_score = candidate, score
            if best is None:
                break
            fixed = best
            changed = True

        fixed = normalize_commitment(fixed, data)
        fixed[~available, :] = 0
        if (np.max(reserve_deficit(fixed)) <= 1.0e-6 and
                np.max(over_generation(fixed)) <= 1.0e-6):
            break
        if not changed:
            break

    fixed = normalize_commitment(fixed, data)
    fixed[~available, :] = 0
    return fixed


def verify(schedule, load, data, reserve_margin=1.05) -> Dict[str, int]:
    pmax, pmin = data.Pmax.numpy(), data.Pmin.numpy()
    min_up_bad, min_down_bad = minimum_time_violations(
        schedule, data.min_up.numpy(), data.min_down.numpy()
    )
    return {
        "shortage_cnt": int(sum(np.sum(schedule[:, t] * pmax) < reserve_margin * load[t] for t in range(data.cfg.hours))),
        "overgen_cnt": int(sum(np.sum(schedule[:, t] * pmin) > load[t] for t in range(data.cfg.hours))),
        "transition_violate_cnt": int(switch_violations(schedule)),
        "min_up_violate_cnt": int(min_up_bad),
        "min_down_violate_cnt": int(min_down_bad),
    }


def metrics(target, prediction, probability) -> Dict[str, float]:
    target, prediction = target.astype(bool), prediction.astype(bool)
    tp = float(np.sum(target & prediction)); tn = float(np.sum(~target & ~prediction))
    fp = float(np.sum(~target & prediction)); fn = float(np.sum(target & ~prediction))
    divide = lambda a, b: float(a / b) if b else 0.0
    precision, recall = divide(tp, tp + fp), divide(tp, tp + fn)
    clipped = np.clip(probability.astype(np.float64), 1.0e-7, 1.0 - 1.0e-7)
    true_float = target.astype(np.float64)
    bce = -np.mean(true_float * np.log(clipped) + (1.0 - true_float) * np.log(1.0 - clipped))
    return {
        "Accuracy": divide(tp + tn, tp + tn + fp + fn), "BCE": float(bce),
        "Precision": precision, "Recall": recall,
        "F1": divide(2.0 * precision * recall, precision + recall),
    }


def evaluate(cfg, data, student, device) -> None:
    student.eval(); test_x = data.test_dataset.tensors[0].to(device)
    with torch.no_grad(): student(test_x[:min(2, len(test_x))])
    probabilities=[]; powers=[]; inference_by_day=[]
    pmin_device = data.Pmin.to(device).view(1, -1, 1)
    pmax_device = data.Pmax.to(device).view(1, -1, 1)
    with torch.no_grad():
        for day in range(len(test_x)):
            if device.type == "cuda": torch.cuda.synchronize()
            started = time.perf_counter()
            status_logits, dispatch_logits = student(test_x[day:day + 1])
            probability = torch.sigmoid(status_logits).view(1, data.num_gen, cfg.hours)
            fraction = torch.sigmoid(dispatch_logits).view(1, data.num_gen, cfg.hours)
            power = probability * (pmin_device + fraction * (pmax_device - pmin_device))
            if device.type == "cuda": torch.cuda.synchronize()
            inference_by_day.append(time.perf_counter() - started)
            probabilities.append(probability.cpu().numpy())
            powers.append(power.cpu().numpy())
    probability_np = np.concatenate(probabilities, axis=0)
    power_np = np.concatenate(powers, axis=0)
    raw = (probability_np >= cfg.decision_threshold).astype(np.int8)
    inference_seconds = float(np.sum(inference_by_day))
    true = data.states_3d[cfg.train_days:].astype(np.int8)
    loads = data.loads[cfg.train_days:]
    fixed = np.empty_like(raw); repair_rows=[]; repair_by_day=[]
    for day in range(len(raw)):
        repair_started = time.perf_counter()
        fixed[day] = safety_net_2383(raw[day], loads[day], data, cfg.reserve_margin)
        repair_by_day.append(time.perf_counter() - repair_started)
        raw_check, fixed_check = verify(raw[day], loads[day], data), verify(fixed[day], loads[day], data)
        repair_rows.append({"Day": cfg.train_days + day + 1, "ChangedBits": int(np.sum(raw[day] != fixed[day])),
                            **{f"Raw_{k}": v for k, v in raw_check.items()}, **{f"Fixed_{k}": v for k, v in fixed_check.items()}})
    repair_seconds = float(np.sum(repair_by_day))
    fixed_failures = [row for row in repair_rows if any(
        row[f"Fixed_{name}"] != 0 for name in (
            "shortage_cnt", "overgen_cnt", "transition_violate_cnt",
            "min_up_violate_cnt", "min_down_violate_cnt",
        )
    )]
    if fixed_failures:
        failed_days = [row["Day"] for row in fixed_failures]
        raise RuntimeError(f"2383 post-processing QA failed on days: {failed_days}")
    print(f"2383 post-processing QA passed for all {len(raw)} test days.")
                                                                                  
    result = metrics(true, raw, probability_np)
    pd.DataFrame([result]).to_csv(cfg.output_dir / "metrics_summary.csv", index=False)
    print("\nOverall raw test metrics (online state 1 is positive):")
    print(pd.DataFrame([result]).to_string(index=False))
    days = np.arange(cfg.train_days + 1, cfg.train_days + 1 + len(raw)); columns = prediction_columns(data.num_gen, cfg.hours)
    exports = {
        "predicted_status_raw.csv": raw, "predicted_status_capacity_fixed.csv": fixed,
        "predicted_status_probability.csv": probability_np, "predicted_proxy_power.csv": power_np,
        "ground_truth_status.csv": true,
    }
    for filename, values in exports.items():
        frame = pd.DataFrame(matlab_aligned_rows(values), columns=columns); frame.insert(0, "Day", days)
        frame.to_csv(cfg.output_dir / filename, index=False)
    pd.DataFrame(repair_rows).to_csv(cfg.output_dir / "repair_log.csv", index=False)
    model_time_by_day = np.asarray(inference_by_day) + np.asarray(repair_by_day)
    pd.DataFrame({
        "Day": days,
        "NNInferenceSeconds": inference_by_day,
        "RepairSeconds": repair_by_day,
        "PredictionAndRepairSeconds": model_time_by_day,
    }).to_csv(cfg.output_dir / "runtime_by_day.csv", index=False)
    pd.DataFrame([{"TestDays": len(raw), "NNInferenceTotalSeconds": inference_seconds,
                   "NNInferencePerDaySeconds": inference_seconds / len(raw),
                   "NNInferenceWorstDaySeconds": float(np.max(inference_by_day)),
                   "RepairTotalSeconds": repair_seconds,
                   "RepairPerDaySeconds": repair_seconds / len(raw),
                   "RepairWorstDaySeconds": float(np.max(repair_by_day)),
                   "PredictionAndRepairAverageSeconds": float(np.mean(model_time_by_day)),
                   "PredictionAndRepairWorstSeconds": float(np.max(model_time_by_day))}]).to_csv(cfg.output_dir / "runtime_summary.csv", index=False)


def smoke_test(cfg, data, teacher, student, device) -> None:
    x, y, load = (v.to(device) for v in next(iter(DataLoader(data.train_dataset, batch_size=2))))
    teacher_logits = teacher(x); status_logits, dispatch_logits = student(x)
    kd = BinaryKnowledgeDistillationLoss(cfg.kd_alpha, cfg.kd_temperature)(status_logits, teacher_logits.detach(), y)[0]
    teacher_losses = TeacherPhysics118(data, cfg.reserve_margin).to(device)(torch.sigmoid(teacher_logits), load)
    student_losses = StudentPhysics118(data, cfg.reserve_margin).to(device)(torch.sigmoid(status_logits / 2), torch.sigmoid(dispatch_logits / 2), load)
    loss = kd + sum(teacher_losses.values()) + sum(student_losses.values())
    loss.backward()
    if not torch.isfinite(loss): raise RuntimeError("Smoke loss is not finite")
    print(f"Smoke test passed: loss={float(loss.detach()):.6f}")


def main() -> None:
    cfg = parse_args(); cfg.output_dir.mkdir(parents=True, exist_ok=True); setup_seed(cfg.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    data = Hourly2383Data(cfg); print(json.dumps(data.summary(), ensure_ascii=False, indent=2))
    print("118 alignment: no PTDF loss, no power.csv supervision, no slack-target fitting, no min-down loss.")
    teacher = TeacherKAN([cfg.hours, *cfg.teacher_hidden, data.num_gen * cfg.hours]).to(device)
    student = DualHeadStudent(cfg.hours, cfg.student_hidden, data.num_gen, cfg.hours).to(device)
    if cfg.smoke_test:
        smoke_test(cfg, data, teacher, student, device); data.check_sources_unchanged(); return
    teacher_path = cfg.output_dir / "best_teacher_2383.pth"
    student_path = cfg.output_dir / "final_student_2383.pth"
    teacher_log = train_teacher(cfg, data, teacher, device, teacher_path)
    if teacher_log: pd.DataFrame(teacher_log).to_csv(cfg.output_dir / "teacher_training_log.csv", index=False)
    student_log = train_student(cfg, data, teacher, student, device, student_path)
    if student_log: pd.DataFrame(student_log).to_csv(cfg.output_dir / "student_training_log.csv", index=False)
    config = asdict(cfg); config["data_dir"], config["output_dir"] = str(cfg.data_dir), str(cfg.output_dir)
    config["teacher_checkpoint"] = str(teacher_path); config["student_checkpoint"] = str(student_path)
    (cfg.output_dir / "run_config.json").write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")
    evaluate(cfg, data, student, device); data.check_sources_unchanged()
    print(f"Dataset hashes verified unchanged. Outputs saved to: {cfg.output_dir}")


if __name__ == "__main__":
    main()
