

import argparse
import hashlib
import json
import os
import math
import time
from pathlib import Path
import numpy as np
import pandas as pd

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset


EXPECTED_DATA_SHA256 = {
    "gen.csv": "7D97E1CF70AA9FD10D6089E5F60C294CA389B79F7F161879AB5C1660215437BD",
    "bus.csv": "4473B66D92001C4D17090604C8057BD62DEADCDA5D2B80E0809E629E9D52D79B",
    "price.csv": "3041676B57501028EAC86B4EB09261CE4CCA1B8DD6A499BE25DA53C5DE028A12",
    "all_busloads.csv": "42ECAA3D7495B0D5797746D98D37B80169A2E488D8CE5A60D311C74EC407C906",
    "state.csv": "98223B19FB2FA12A0D246DAFE38CB14819A3A21F306509DE5EE4DE59FD51B071",
}


def validate_read_only_dataset(data_dir):
    data_dir = Path(data_dir)
    for filename, expected in EXPECTED_DATA_SHA256.items():
        path = data_dir / filename
        if not path.is_file():
            raise FileNotFoundError(f"Required immutable dataset file is missing: {path}")
        digest = hashlib.sha256()
        with open(path, "rb") as file:
            for chunk in iter(lambda: file.read(1024 * 1024), b""):
                digest.update(chunk)
        actual = digest.hexdigest().upper()
        if actual != expected:
            raise RuntimeError(
                f"Dataset integrity check failed for {path}: "
                f"expected {expected}, found {actual}. Training was stopped."
            )


                                                              
                
                                                              
class KANLinear(nn.Module):
    def __init__(self, in_features, out_features, grid_size=5, spline_order=3, scale_noise=0.1):
        super(KANLinear, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.grid_size = grid_size
        self.spline_order = spline_order
        self.scale_noise = scale_noise

        self.base_weight = nn.Parameter(torch.Tensor(out_features, in_features))
        self.spline_weight = nn.Parameter(torch.Tensor(out_features, in_features, grid_size + spline_order))
        self.spline_scaler = nn.Parameter(torch.Tensor(out_features, in_features))

        grid_range = [-1, 1]
        h = (grid_range[1] - grid_range[0]) / grid_size
        grid = (
            (torch.arange(-spline_order, grid_size + spline_order + 1) * h + grid_range[0])
            .expand(in_features, -1)
            .contiguous()
        )
        self.register_buffer("grid", grid)
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.kaiming_uniform_(self.base_weight, a=math.sqrt(5))
        with torch.no_grad():
            noise = (
                (torch.rand(self.grid_size + 1, self.in_features, self.out_features) - 0.5)
                * self.scale_noise / self.grid_size
            )
            x_eval = self.grid.T[self.spline_order: -self.spline_order]
            self.spline_weight.data.copy_(self.curve2coeff(x_eval, noise))
            nn.init.kaiming_uniform_(self.spline_scaler, a=math.sqrt(5))

    def b_splines(self, x: torch.Tensor):
        grid = self.grid
        x = x.unsqueeze(-1)
        bases = ((x >= grid[:, :-1]) & (x < grid[:, 1:])).to(x.dtype)
        for k in range(1, self.spline_order + 1):
            bases = (
                ((x - grid[:, : -(k + 1)]) / (grid[:, k:-1] - grid[:, : -(k + 1)]) * bases[:, :, :-1])
                + ((grid[:, k + 1:] - x) / (grid[:, k + 1:] - grid[:, 1:(-k)]) * bases[:, :, 1:])
            )
        return bases.contiguous()

    def curve2coeff(self, x: torch.Tensor, y: torch.Tensor):
        A = self.b_splines(x).transpose(0, 1)
        B = y.transpose(0, 1)
        solution = torch.linalg.lstsq(A, B).solution
        return solution.permute(2, 0, 1).contiguous()

    def forward(self, x: torch.Tensor):
        base_output = F.linear(F.silu(x), self.base_weight)
        scaled_spline_weight = self.spline_weight * self.spline_scaler.unsqueeze(-1)
        spline_output = F.linear(
            self.b_splines(x).view(x.size(0), -1),
            scaled_spline_weight.view(self.out_features, -1)
        )
        return base_output + spline_output


class TeacherKAN(nn.Module):
    def __init__(self, layers_hidden):
        super(TeacherKAN, self).__init__()
        self.layers = nn.ModuleList(
            [KANLinear(in_f, out_f) for in_f, out_f in zip(layers_hidden[:-1], layers_hidden[1:])]
        )

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return x


                                                              
                      
                                                              
class DualHeadStudentMLP(nn.Module):
    def __init__(self, input_dim, hidden_dim, num_gen):
        super(DualHeadStudentMLP, self).__init__()
        self.num_gen = num_gen
        self.T = 24
        out_dim = num_gen * self.T

        self.backbone = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
        )

        self.u_head = nn.Linear(hidden_dim, out_dim)
        self.alpha_head = nn.Linear(hidden_dim, out_dim)

    def forward(self, x):
        feat = self.backbone(x)
        u_logits = self.u_head(feat)
        alpha_logits = self.alpha_head(feat)
        return u_logits, alpha_logits


                                                              
         
                                                              
class PowerSystemData:
    def __init__(self, data_dir):
        self.data_dir = Path(data_dir)
        validate_read_only_dataset(self.data_dir)
        self.gen = pd.read_csv(self.data_dir / "gen.csv")
        self.bus = pd.read_csv(self.data_dir / "bus.csv")
        price_path = self.data_dir / "price.csv"
        self.price = pd.read_csv(price_path) if price_path.exists() else None

        self.Pmax = torch.tensor(self.gen["MaxProd"].values, dtype=torch.float32)
        self.Pmin = torch.tensor(self.gen["MinProd"].values, dtype=torch.float32)
        self.RampUp = torch.tensor(self.gen["RampUp"].values, dtype=torch.float32)
        if "RampDown" in self.gen.columns:
            self.RampDown = torch.tensor(self.gen["RampDown"].values, dtype=torch.float32)
        else:
            self.RampDown = torch.tensor(self.gen["RampUp"].values, dtype=torch.float32)

        if "StartRamp" in self.gen.columns:
            self.StartRamp = torch.tensor(self.gen["StartRamp"].values, dtype=torch.float32)
        elif "StartUpRamp" in self.gen.columns:
            self.StartRamp = torch.tensor(self.gen["StartUpRamp"].values, dtype=torch.float32)
        else:
            self.StartRamp = torch.maximum(self.Pmin, self.RampUp)

        if "ShutRamp" in self.gen.columns:
            self.ShutRamp = torch.tensor(self.gen["ShutRamp"].values, dtype=torch.float32)
        elif "ShutDownRamp" in self.gen.columns:
            self.ShutRamp = torch.tensor(self.gen["ShutDownRamp"].values, dtype=torch.float32)
        else:
            self.ShutRamp = torch.maximum(self.Pmin, self.RampDown)

        self.min_up = torch.tensor(self.gen.get("MinTU", [3] * len(self.gen)), dtype=torch.int32)
        if "MinTD" in self.gen.columns:
            self.min_down = torch.tensor(self.gen["MinTD"].values, dtype=torch.int32)
        else:
            self.min_down = torch.full((len(self.gen),), 3, dtype=torch.int32)
        self.num_gen = len(self.gen)

    def get_train_test_data(self, train_ratio=0.8):
        loads_df = pd.read_csv(self.data_dir / "all_busloads.csv", header=0)
        loads_val = (
            loads_df.values[:, 1:]
            if isinstance(loads_df.values[0, 0], str) or loads_df.shape[1] == 366
            else loads_df.values
        )

        sys_load_24h = loads_val.reshape(len(self.bus), 24, loads_val.shape[1]).sum(axis=0)
        X_all = torch.tensor(sys_load_24h.T, dtype=torch.float32)

        train_days = int(len(X_all) * train_ratio)
        X_train_raw = X_all[:train_days]
        X_norm_all = (X_all - X_train_raw.mean()) / (X_train_raw.std() + 1e-6)

        Y_df = pd.read_csv(self.data_dir / "state.csv", header=0)
        if Y_df.shape[0] == self.num_gen * 24:
            Y_df = Y_df.T
        Y_raw = torch.tensor(
            Y_df.iloc[:, 1:].values if "Day" in Y_df.columns else Y_df.values,
            dtype=torch.float32
        )
        Y_all = Y_raw.view(-1, 24, self.num_gen).transpose(1, 2).reshape(-1, self.num_gen * 24)

        min_len = min(len(X_all), len(Y_all))
        return (
            TensorDataset(
                X_norm_all[:min_len][:train_days],
                Y_all[:min_len][:train_days],
                X_all[:min_len][:train_days],
            ),
            TensorDataset(
                X_norm_all[:min_len][train_days:],
                Y_all[:min_len][train_days:],
                X_all[:min_len][train_days:],
            ),
            train_days,
        )


                                                              
            
                                                              
class BinaryKnowledgeDistillationLoss(nn.Module):
    def __init__(self, alpha=0.5, temperature=2.0):
        super().__init__()
        self.alpha = alpha
        self.temperature = temperature
        self.bce = nn.BCELoss()
        self.mse = nn.MSELoss()

    def forward(self, student_u_logits, teacher_u_logits, true_u):
        hard_prob = torch.sigmoid(student_u_logits)
        hard_loss = self.bce(hard_prob, true_u)

        T = self.temperature
        student_soft = torch.sigmoid(student_u_logits / T)
        teacher_soft = torch.sigmoid(teacher_u_logits / T)
        soft_loss = self.mse(student_soft, teacher_soft)

        total = self.alpha * hard_loss + (1.0 - self.alpha) * soft_loss
        return total, hard_loss, soft_loss


                                                              
                           
                                                              
class DualHeadPhysicsLoss(nn.Module):
    def __init__(
        self,
        sys_data,
        smooth_beta=12.0,
        scale_reserve=1.0,
        scale_balance=2.0,
        scale_ramp=2.0,
        scale_minup=1.0,
        scale_switch=0.5,
    ):
        super().__init__()
        self.num_gen = sys_data.num_gen
        self.T = 24

        self.register_buffer("Pmax", sys_data.Pmax.clone().detach().float())
        self.register_buffer("Pmin", sys_data.Pmin.clone().detach().float())
        self.register_buffer("RampUp", sys_data.RampUp.clone().detach().float())
        self.register_buffer("RampDown", sys_data.RampDown.clone().detach().float())
        self.register_buffer("StartRamp", sys_data.StartRamp.clone().detach().float())
        self.register_buffer("ShutRamp", sys_data.ShutRamp.clone().detach().float())
        self.register_buffer("min_up", sys_data.min_up.clone().detach().int())
        self.min_up_values = sorted(
            int(value) for value in torch.unique(sys_data.min_up).tolist() if value > 1
        )

        self.smooth_beta = smooth_beta
        self.scale_reserve = scale_reserve
        self.scale_balance = scale_balance
        self.scale_ramp = scale_ramp
        self.scale_minup = scale_minup
        self.scale_switch = scale_switch

    def smooth_positive(self, x):
        return F.softplus(self.smooth_beta * x) / self.smooth_beta

    def build_proxy_dispatch(self, u_prob, alpha_prob):
        B = u_prob.shape[0]
        u = u_prob.view(B, self.num_gen, self.T)
        alpha = alpha_prob.view(B, self.num_gen, self.T)

        Pmin = self.Pmin.view(1, self.num_gen, 1)
        Pmax = self.Pmax.view(1, self.num_gen, 1)

        p_hat = u * (Pmin + alpha * (Pmax - Pmin))
        return u, alpha, p_hat

    def forward(self, u_prob, alpha_prob, load_mw):
        B = u_prob.shape[0]
        device = u_prob.device

        u, alpha, p_hat = self.build_proxy_dispatch(u_prob, alpha_prob)

        Pmax = self.Pmax.view(1, self.num_gen, 1)
        norm_base = load_mw + 1e-4

        reserve_cap = (u * Pmax).sum(dim=1)
        violation_reserve = self.smooth_positive(load_mw * 1.05 - reserve_cap) / norm_base
        loss_reserve = self.scale_reserve * torch.mean(violation_reserve ** 2)

        total_p = p_hat.sum(dim=1)
        balance_error = (total_p - load_mw) / norm_base
        loss_balance = self.scale_balance * torch.mean(balance_error ** 2)

        RU = self.RampUp.view(1, self.num_gen, 1)
        RD = self.RampDown.view(1, self.num_gen, 1)
        Pmin = self.Pmin.view(1, self.num_gen, 1)

                                        
                                                      
                                                      
                                                               
        u_prev = u[:, :, :-1]
        u_curr = u[:, :, 1:]
        delta_p = p_hat[:, :, 1:] - p_hat[:, :, :-1]

        startup = torch.clamp(u_curr - u_prev, min=0.0, max=1.0)
        shutdown = torch.clamp(u_prev - u_curr, min=0.0, max=1.0)

        ramp_up_limit = RU * u_prev + Pmin * startup
        ramp_down_limit = RD * u_prev + Pmin * shutdown

        violation_ramp_up = self.smooth_positive(delta_p - ramp_up_limit)
        violation_ramp_down = self.smooth_positive(-delta_p - ramp_down_limit)
        loss_ramp = self.scale_ramp * torch.mean(violation_ramp_up ** 2 + violation_ramp_down ** 2)

        delta_u = u[:, :, 1:] - u[:, :, :-1]
        violation_min_up = torch.zeros((), device=device)
        abs_delta = torch.abs(delta_u)
        for ut in self.min_up_values:
            generator_mask = self.min_up == ut
            window_diff = F.avg_pool1d(
                abs_delta[:, generator_mask, :], kernel_size=ut, stride=1
            ) * ut
            violation_min_up = violation_min_up + torch.sum(
                self.smooth_positive(window_diff - 1.0)
            )
        violation_min_up = violation_min_up / (B * self.num_gen * self.T)
        loss_minup = self.scale_minup * (violation_min_up ** 2)

                                                              
                                                       
        switch_count = torch.sum(torch.abs(delta_u), dim=2)          
        penalty_switch = self.smooth_positive(switch_count - 1.0)
        loss_switch = self.scale_switch * torch.mean(penalty_switch ** 2)

        stats = {
            "reserve_mean": violation_reserve.mean().detach(),
            "balance_rmse": torch.sqrt(torch.mean(balance_error ** 2)).detach(),
            "ramp_up_mean": violation_ramp_up.mean().detach(),
            "ramp_down_mean": violation_ramp_down.mean().detach(),
            "minup_mean": violation_min_up.detach(),
            "switch_mean": penalty_switch.mean().detach(),
        }

        return {
            "loss_reserve": loss_reserve,
            "loss_balance": loss_balance,
            "loss_ramp": loss_ramp,
            "loss_minup": loss_minup,
            "loss_switch": loss_switch,
            "stats": stats,
        }


                                                              
               
                                                              
class RobustNTKGradientWeightingV2:
    def __init__(
        self,
        device,
        alpha=0.9,
        ema_norm=0.95,
        weight_min=5e-2,
        weight_max=5e2,
        grad_floor=1e-10,
        participation_floor=0.25,
        eps=1e-12,
    ):
        self.device = device
        self.alpha = alpha
        self.ema_norm = ema_norm
        self.weight_min = weight_min
        self.weight_max = weight_max
        self.grad_floor = grad_floor
        self.participation_floor = participation_floor
        self.eps = eps

        self.weights = {
            "reserve": torch.tensor(1.0, device=device),
            "balance": torch.tensor(1.0, device=device),
            "ramp": torch.tensor(1.0, device=device),
            "minup": torch.tensor(1.0, device=device),
            "switch": torch.tensor(1.0, device=device),
        }

        self.norms = {
            "reserve": torch.tensor(1.0, device=device),
            "balance": torch.tensor(1.0, device=device),
            "ramp": torch.tensor(1.0, device=device),
            "minup": torch.tensor(1.0, device=device),
            "switch": torch.tensor(1.0, device=device),
        }

    def _update_norm(self, name, raw_loss):
        with torch.no_grad():
            self.norms[name] = self.ema_norm * self.norms[name] + (1.0 - self.ema_norm) * raw_loss.detach()

    def _normalize_loss(self, name, loss):
        return loss / (self.norms[name] + self.eps)

    def _grad_stat(self, loss, shared_params):
        if loss is None or not torch.isfinite(loss):
            return None
        grads = torch.autograd.grad(loss, shared_params, retain_graph=True, allow_unused=True)
        vals = []
        for g in grads:
            if g is not None and torch.isfinite(g).all():
                vals.append(torch.mean(torch.abs(g)))
        if not vals:
            return None
        return torch.mean(torch.stack(vals))

    def compute_weights(self, loss_task, phys_losses, shared_params):
        for k, v in phys_losses.items():
            self._update_norm(k, v)

        grad_task = self._grad_stat(loss_task, shared_params)
        if grad_task is None or grad_task < self.grad_floor:
            grad_task = torch.tensor(1.0, device=self.device)

        logs = {}
        out_weights = {}

        for name, raw_loss in phys_losses.items():
            phys_loss_norm = self._normalize_loss(name, raw_loss)
            grad_phys = self._grad_stat(phys_loss_norm, shared_params)
            inactive = 0

            if grad_phys is None or grad_phys < self.grad_floor:
                inactive = 1
                hat_w = torch.clamp(
                    self.weights[name] * (1.0 + self.participation_floor),
                    min=self.weight_min,
                    max=self.weight_max,
                )
            else:
                hat_w = grad_task / (grad_phys + self.eps)
                hat_w = torch.clamp(hat_w, min=self.weight_min, max=self.weight_max)

            with torch.no_grad():
                self.weights[name] = self.alpha * self.weights[name] + (1.0 - self.alpha) * hat_w

            out_weights[name] = self.weights[name].detach()

        return out_weights, logs


def collect_shared_backbone_params(model: nn.Module):
    params = []
    for name, p in model.named_parameters():
        if name.startswith("backbone") and p.requires_grad and p.dim() >= 2:
            params.append(p)
    if not params:
        raise RuntimeError("No shared backbone parameters found for NTK weighting.")
    return params

def physics_schedule(epoch, warmup_epochs, ramp_epochs):
    if epoch < warmup_epochs:
        return 0.0
    progress = min(1.0, (epoch - warmup_epochs + 1) / max(1, ramp_epochs))
    return progress


                                                              
                         
                
                                                              
def heuristic_safety_net_windowed(u_matrix, load_profile, gen_df, price_df=None, reserve_margin=1.05, max_iter=20):
    fixed_u = u_matrix.copy().astype(int)
    num_gen, T = fixed_u.shape

    Pmax = gen_df["MaxProd"].values.astype(float)
    Pmin = gen_df["MinProd"].values.astype(float)
    min_up = gen_df["MinTU"].values.astype(int) if "MinTU" in gen_df.columns else np.full(num_gen, 3, dtype=int)
    min_down = gen_df["MinTD"].values.astype(int) if "MinTD" in gen_df.columns else np.full(num_gen, 3, dtype=int)

    if price_df is not None and "b" in price_df.columns:
        cheap_order = np.argsort(price_df["b"].values)
    else:
        cheap_order = np.argsort(-Pmax)
    expensive_order = cheap_order[::-1]

    def apply_minup_after_start(u, g, t):
        end = min(T, t + max(1, int(min_up[g])))
        u[g, t:end] = 1

    def apply_mindown_after_stop(u, g, t):
        end = min(T, t + max(1, int(min_down[g])))
        u[g, t:end] = 0

                              
    for g in range(num_gen):
        t = 1
        while t < T:
            if fixed_u[g, t] != fixed_u[g, t - 1]:
                if fixed_u[g, t] == 1:
                    apply_minup_after_start(fixed_u, g, t)
                    t += max(1, int(min_up[g]))
                else:
                    apply_mindown_after_stop(fixed_u, g, t)
                    t += max(1, int(min_down[g]))
            else:
                t += 1

    for _ in range(max_iter):
        changed = False

        for t in range(T):
            req_capacity = reserve_margin * load_profile[t]
            curr_pmax = np.sum(fixed_u[:, t] * Pmax)
            curr_pmin = np.sum(fixed_u[:, t] * Pmin)

            if curr_pmax < req_capacity:
                for g in cheap_order:
                    if fixed_u[g, t] == 0:
                        candidate = fixed_u.copy()
                        apply_minup_after_start(candidate, g, t)
                        fixed_u = candidate
                        changed = True
                        curr_pmax = np.sum(fixed_u[:, t] * Pmax)
                        curr_pmin = np.sum(fixed_u[:, t] * Pmin)
                        if curr_pmax >= req_capacity:
                            break

            curr_pmax = np.sum(fixed_u[:, t] * Pmax)
            curr_pmin = np.sum(fixed_u[:, t] * Pmin)
            if curr_pmin > load_profile[t]:
                for g in expensive_order:
                    if fixed_u[g, t] == 1:
                        candidate = fixed_u.copy()
                        apply_mindown_after_stop(candidate, g, t)
                        new_pmax = np.sum(candidate[:, t] * Pmax)
                        new_pmin = np.sum(candidate[:, t] * Pmin)
                        if new_pmax >= req_capacity:
                            fixed_u = candidate
                            changed = True
                            curr_pmax = new_pmax
                            curr_pmin = new_pmin
                            if curr_pmin <= load_profile[t]:
                                break

                                                
        for g in range(num_gen):
            t = 1
            while t < T:
                if fixed_u[g, t] != fixed_u[g, t - 1]:
                    before = fixed_u.copy()
                    if fixed_u[g, t] == 1:
                        apply_minup_after_start(fixed_u, g, t)
                        t += max(1, int(min_up[g]))
                    else:
                        apply_mindown_after_stop(fixed_u, g, t)
                        t += max(1, int(min_down[g]))
                    if not np.array_equal(before, fixed_u):
                        changed = True
                else:
                    t += 1

        if not changed:
            break

    return fixed_u

def count_minup_mindown_violations(u_matrix, gen_df):
    num_gen, T = u_matrix.shape

    min_up = gen_df["MinTU"].values.astype(int) if "MinTU" in gen_df.columns else np.full(num_gen, 3)
    min_down = gen_df["MinTD"].values.astype(int) if "MinTD" in gen_df.columns else np.full(num_gen, 3)

    minup_cnt = 0
    mindown_cnt = 0

    for g in range(num_gen):
        u = u_matrix[g]

        for t in range(1, T):
                             
            if u[t - 1] == 0 and u[t] == 1:
                end = min(T, t + min_up[g])
                if np.any(u[t:end] != 1):
                    minup_cnt += 1

                              
            if u[t - 1] == 1 and u[t] == 0:
                end = min(T, t + min_down[g])
                if np.any(u[t:end] != 0):
                    mindown_cnt += 1

    return minup_cnt, mindown_cnt


def final_reserve_patch_safe(fixed_u, load_profile, gen_df, price_df=None, reserve_margin=1.05):
    fixed_u = fixed_u.copy().astype(int)
    num_gen, T = fixed_u.shape

    Pmax = gen_df["MaxProd"].values.astype(float)
    min_up = gen_df["MinTU"].values.astype(int) if "MinTU" in gen_df.columns else np.full(num_gen, 3)

    if price_df is not None and "b" in price_df.columns:
        cheap_order = np.argsort(price_df["b"].values)
    else:
        cheap_order = np.argsort(-Pmax)

    for t in range(T):
        required_capacity = reserve_margin * load_profile[t]

        while np.sum(fixed_u[:, t] * Pmax) < required_capacity:
            best_candidate = None
            best_score = None

            for g in cheap_order:
                if fixed_u[g, t] == 1:
                    continue

                candidate = fixed_u.copy()
                end = min(T, t + max(1, int(min_up[g])))

                                           
                candidate[g, t:end] = 1

                minup_cnt, mindown_cnt = count_minup_mindown_violations(candidate, gen_df)

                                               
                score = mindown_cnt * 1000 + minup_cnt * 100 + np.sum(candidate - fixed_u)

                if best_score is None or score < best_score:
                    best_score = score
                    best_candidate = candidate

                if minup_cnt == 0 and mindown_cnt == 0:
                    break

            if best_candidate is None:
                break

            fixed_u = best_candidate

    return fixed_u



def transition_count_1d(u_g):
    return int(np.sum(np.abs(np.diff(u_g.astype(int)))))


def count_daily_switch_violations(u_matrix):
    return int(sum(transition_count_1d(u_matrix[g, :]) > 1 for g in range(u_matrix.shape[0])))


def enforce_daily_switch_limit(u_matrix):
    fixed_u = u_matrix.copy().astype(int)
    num_gen, T = fixed_u.shape
    for g in range(num_gen):
        transitions = np.where(np.diff(fixed_u[g, :]) != 0)[0]
        if len(transitions) > 1:
            keep = transitions[0]
            fixed_u[g, keep + 1:] = fixed_u[g, keep + 1]
    return fixed_u


def make_online_from_t_with_one_switch(u_matrix, g, t):
    cand = u_matrix.copy().astype(int)
    cand[g, t:] = 1
    if transition_count_1d(cand[g, :]) > 1:
        cand[g, :] = 1
    return cand


def make_offline_from_t_with_one_switch(u_matrix, g, t):
    cand = u_matrix.copy().astype(int)
    cand[g, t:] = 0
    if transition_count_1d(cand[g, :]) > 1:
        cand[g, :] = 0
    return cand


def heuristic_safety_net_daily_switch(u_matrix, load_profile, gen_df, price_df=None, reserve_margin=1.05, max_iter=20):
    fixed_u = enforce_daily_switch_limit(u_matrix.copy().astype(int))
    num_gen, T = fixed_u.shape
    Pmax = gen_df["MaxProd"].values.astype(float)
    Pmin = gen_df["MinProd"].values.astype(float)
    if price_df is not None and "b" in price_df.columns:
        cheap_order = np.argsort(price_df["b"].values)
    else:
        cheap_order = np.argsort(-Pmax)
    expensive_order = cheap_order[::-1]

    for _ in range(max_iter):
        changed = False
        for t in range(T):
            req_capacity = reserve_margin * load_profile[t]
            if np.sum(fixed_u[:, t] * Pmax) < req_capacity:
                best_candidate, best_score = None, None
                for g in cheap_order:
                    if fixed_u[g, t] == 1:
                        continue
                    cand = make_online_from_t_with_one_switch(fixed_u, g, t)
                    if np.sum(cand[:, t] * Pmax) + 1e-6 < req_capacity:
                        continue
                    pmin_all = np.array([np.sum(cand[:, tt] * Pmin) for tt in range(T)])
                    over_hours = int(np.sum(pmin_all > load_profile + 1e-6))
                    switch_viol = count_daily_switch_violations(cand)
                    changed_bits = int(np.sum(np.abs(cand - fixed_u)))
                    score = switch_viol * 10**6 + over_hours * 10**4 + changed_bits
                    if best_score is None or score < best_score:
                        best_score, best_candidate = score, cand
                    if switch_viol == 0 and over_hours == 0:
                        break
                if best_candidate is not None:
                    fixed_u, changed = best_candidate, True

            if np.sum(fixed_u[:, t] * Pmin) > load_profile[t] + 1e-6:
                best_candidate, best_score = None, None
                for g in expensive_order:
                    if fixed_u[g, t] == 0:
                        continue
                    cand = make_offline_from_t_with_one_switch(fixed_u, g, t)
                    reserve_ok = all(np.sum(cand[:, tt] * Pmax) + 1e-6 >= reserve_margin * load_profile[tt] for tt in range(T))
                    if not reserve_ok:
                        continue
                    pmin_all = np.array([np.sum(cand[:, tt] * Pmin) for tt in range(T)])
                    over_hours = int(np.sum(pmin_all > load_profile + 1e-6))
                    switch_viol = count_daily_switch_violations(cand)
                    changed_bits = int(np.sum(np.abs(cand - fixed_u)))
                    score = switch_viol * 10**6 + over_hours * 10**4 + changed_bits
                    if best_score is None or score < best_score:
                        best_score, best_candidate = score, cand
                    if switch_viol == 0 and over_hours == 0:
                        break
                if best_candidate is not None:
                    fixed_u, changed = best_candidate, True
        fixed_u = enforce_daily_switch_limit(fixed_u)
        if not changed:
            break
    return fixed_u


def verify_schedule_matrix(u_matrix, load_profile, gen_df, reserve_margin=1.05):
    num_gen = len(gen_df)
    Pmax = gen_df["MaxProd"].values.astype(float)
    Pmin = gen_df["MinProd"].values.astype(float)

    shortage_cnt = 0
    overgen_cnt = 0
    transition_violate_cnt = 0

    for g in range(num_gen):
        transitions = np.sum(np.abs(np.diff(u_matrix[g, :])))
        if transitions > 1:
            transition_violate_cnt += 1

    for t in range(24):
        req = reserve_margin * load_profile[t]
        curr_pmax = np.sum(u_matrix[:, t] * Pmax)
        curr_pmin = np.sum(u_matrix[:, t] * Pmin)

        if curr_pmax < req:
            shortage_cnt += 1
        if curr_pmin > load_profile[t]:
            overgen_cnt += 1

    return {
        "shortage_cnt": shortage_cnt,
        "overgen_cnt": overgen_cnt,
        "transition_violate_cnt": transition_violate_cnt,
    }


                                                              
         
                                                              
def _legacy_reference_main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    sys_data = PowerSystemData()
    train_dataset, test_dataset, train_days = sys_data.get_train_test_data(train_ratio=0.8)
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)

    input_dim = 24
    num_gen = sys_data.num_gen
    out_dim = num_gen * 24

    teacher_ckpt = "best_teacher_delete.pth"
    student_ckpt = "dualhead_student_v7_matlab_aligned.pth"

    pred_u_raw_csv = "predicted_status_dualhead_v7_matlab_aligned_raw.csv"
    pred_u_fixed_csv = "predicted_status_dualhead_v7_matlab_aligned_fixed.csv"
    pred_p_csv = "predicted_proxy_dispatch_dualhead_v7_matlab_aligned.csv"

    log_dir = "dualhead_logs_v7_matlab_aligned"
    os.makedirs(log_dir, exist_ok=True)

    print("\n>>> 加载 Teacher 模型 (KAN) ...")
    teacher_model = TeacherKAN([input_dim, 128, 128, out_dim]).to(device)
    if not os.path.exists(teacher_ckpt):
        raise FileNotFoundError(f"未找到 Teacher 权重: {teacher_ckpt}")
    teacher_model.load_state_dict(torch.load(teacher_ckpt, map_location=device))
    teacher_model.eval()
    for p in teacher_model.parameters():
        p.requires_grad = False

    print(">>> 初始化 Dual-head Student 模型 ...")
    student_model = DualHeadStudentMLP(input_dim, hidden_dim=256, num_gen=num_gen).to(device)
    optimizer = optim.Adam(student_model.parameters(), lr=0.002)

    kd_criterion = BinaryKnowledgeDistillationLoss(alpha=0.5, temperature=2.0)
    phy_criterion = DualHeadPhysicsLoss(sys_data)
    ntk_optimizer = RobustNTKGradientWeightingV2(device=device)

    shared_params = collect_shared_backbone_params(student_model)

    epochs = 250
    warmup_epochs = 8
    ramp_epochs = 25
    physics_temp_u = 2.0
    physics_temp_alpha = 2.0

    epoch_logs = []
    batch_logs = []

    print("\n>>> 开始训练 Dual-head V7 MATLAB-aligned ...")
    global_step = 0
    for epoch in range(epochs):
        student_model.train()
        physics_scale = physics_schedule(epoch, warmup_epochs, ramp_epochs)

        kd_vals, total_vals = [], []
        reserve_vals, balance_vals, ramp_vals, minup_vals, switch_vals = [], [], [], [], []

        for batch_idx, (x_norm, y_true, x_raw) in enumerate(train_loader):
            x_norm = x_norm.to(device)
            y_true = y_true.to(device)
            x_raw = x_raw.to(device)

            optimizer.zero_grad()

            with torch.no_grad():
                teacher_u_logits = teacher_model(x_norm)

            student_u_logits, student_alpha_logits = student_model(x_norm)

            loss_kd, hard_loss, soft_loss = kd_criterion(student_u_logits, teacher_u_logits, y_true)

            u_prob_phys = torch.sigmoid(student_u_logits / physics_temp_u)
            alpha_prob_phys = torch.sigmoid(student_alpha_logits / physics_temp_alpha)

            phys_out = phy_criterion(u_prob_phys, alpha_prob_phys, x_raw)
            phys_losses = {
                "reserve": phys_out["loss_reserve"],
                "balance": phys_out["loss_balance"],
                "ramp": phys_out["loss_ramp"],
                "minup": phys_out["loss_minup"],
                "switch": phys_out["loss_switch"],
            }

            if physics_scale == 0.0:
                loss_total = loss_kd
                ntk_logs = {"grad_task": np.nan}
                for k in phys_losses.keys():
                    ntk_logs[f"grad_{k}"] = np.nan
                    ntk_logs[f"hat_w_{k}"] = np.nan
                    ntk_logs[f"w_{k}"] = 1.0
                    ntk_logs[f"inactive_{k}"] = 0
                    ntk_logs[f"norm_{k}"] = 1.0
            else:
                weights, ntk_logs = ntk_optimizer.compute_weights(loss_kd, phys_losses, shared_params)
                phys_total = sum(weights[k] * phys_losses[k] for k in phys_losses.keys())
                loss_total = loss_kd + physics_scale * phys_total

            loss_total.backward()
            torch.nn.utils.clip_grad_norm_(student_model.parameters(), max_norm=1.0)
            optimizer.step()

            kd_vals.append(float(loss_kd.item()))
            total_vals.append(float(loss_total.item()))
            reserve_vals.append(float(phys_out["loss_reserve"].item()))
            balance_vals.append(float(phys_out["loss_balance"].item()))
            ramp_vals.append(float(phys_out["loss_ramp"].item()))
            minup_vals.append(float(phys_out["loss_minup"].item()))
            switch_vals.append(float(phys_out["loss_switch"].item()))

            batch_logs.append({
                "epoch": epoch + 1,
                "batch_idx": batch_idx,
                "global_step": global_step,
                "physics_scale": physics_scale,
                "loss_kd": float(loss_kd.item()),
                "hard_loss": float(hard_loss.item()),
                "soft_loss": float(soft_loss.item()),
                "loss_total": float(loss_total.item()),
                "loss_reserve": float(phys_out["loss_reserve"].item()),
                "loss_balance": float(phys_out["loss_balance"].item()),
                "loss_ramp": float(phys_out["loss_ramp"].item()),
                "loss_minup": float(phys_out["loss_minup"].item()),
                "loss_switch": float(phys_out["loss_switch"].item()),
                "reserve_mean": phys_out["stats"]["reserve_mean"],
                "balance_rmse": phys_out["stats"]["balance_rmse"],
                "ramp_up_mean": phys_out["stats"]["ramp_up_mean"],
                "ramp_down_mean": phys_out["stats"]["ramp_down_mean"],
                "minup_mean": phys_out["stats"]["minup_mean"],
                "switch_mean": phys_out["stats"]["switch_mean"],
                **ntk_logs,
            })
            global_step += 1

        epoch_logs.append({
            "epoch": epoch + 1,
            "physics_scale": physics_scale,
            "loss_kd_mean": float(np.mean(kd_vals)),
            "loss_total_mean": float(np.mean(total_vals)),
            "loss_reserve_mean": float(np.mean(reserve_vals)),
            "loss_balance_mean": float(np.mean(balance_vals)),
            "loss_ramp_mean": float(np.mean(ramp_vals)),
            "loss_minup_mean": float(np.mean(minup_vals)),
            "loss_switch_mean": float(np.mean(switch_vals)),
        })

        if (epoch + 1) % 10 == 0:
            print(
                f"Epoch {epoch+1:03d} | physics_scale={physics_scale:.2f} | "
                f"KD={np.mean(kd_vals):.6f} | reserve={np.mean(reserve_vals):.6f} | "
                f"balance={np.mean(balance_vals):.6f} | ramp={np.mean(ramp_vals):.6f}"
            )

                                                              
                                  
                                                              
    print("\n>>> Dual-head V5 推理（raw + safety net）...")
    student_model.eval()
    test_X_norm = test_dataset.tensors[0].to(device)
    test_X_raw = test_dataset.tensors[2].cpu().numpy()

                      
                                                                 
    t_infer_start = time.time()
    with torch.no_grad():
        u_logits, alpha_logits = student_model(test_X_norm)
        u_prob = torch.sigmoid(u_logits)
        alpha_prob = torch.sigmoid(alpha_logits)

        u_pred = (u_prob > 0.5).int().cpu().numpy()

        B = u_prob.shape[0]
        u_prob_3d = u_prob.view(B, num_gen, 24)
        alpha_prob_3d = alpha_prob.view(B, num_gen, 24)

        Pmin = sys_data.Pmin.view(1, num_gen, 1).to(device)
        Pmax = sys_data.Pmax.view(1, num_gen, 1).to(device)
        p_hat = u_prob_3d * (Pmin + alpha_prob_3d * (Pmax - Pmin))
        p_hat_np = p_hat.cpu().numpy()

    nn_inference_time_total = time.time() - t_infer_start
    nn_inference_time_per_day = nn_inference_time_total / max(1, len(u_pred))

              
    u_pred_reshaped = np.zeros_like(u_pred)
    for d in range(len(u_pred)):
        u_day = u_pred[d].reshape(num_gen, 24)
        u_pred_reshaped[d] = u_day.T.flatten()

    cols = [f"Gen{i+1}_h{t+1}" for t in range(24) for i in range(num_gen)]
    df_u_raw = pd.DataFrame(u_pred_reshaped, columns=cols)
    df_u_raw.insert(0, "Day", range(train_days + 1, train_days + 1 + len(df_u_raw)))
    df_u_raw.to_csv(pred_u_raw_csv, index=False)

                  
    p_flat = []
    for d in range(p_hat_np.shape[0]):
        p_flat.append(p_hat_np[d].T.reshape(-1))
    df_p = pd.DataFrame(np.array(p_flat), columns=cols)
    df_p.insert(0, "Day", range(train_days + 1, train_days + 1 + len(df_p)))
    df_p.to_csv(pred_p_csv, index=False)

               
    fixed_status_rows = []
    repair_rows = []
    runtime_rows = []

    t_safety_total_start = time.time()

    for d in range(len(u_pred)):
        t_repair_start = time.time()

        u_day = u_pred[d].reshape(num_gen, 24)
        load_day = test_X_raw[d]

        raw_metrics = verify_schedule_matrix(u_day, load_day, sys_data.gen, reserve_margin=1.05)
        fixed_u_day = heuristic_safety_net_daily_switch(
            u_day,
            load_day,
            sys_data.gen,
            sys_data.price,
            reserve_margin=1.05,
            max_iter=20,
        )

        fixed_metrics = verify_schedule_matrix(fixed_u_day, load_day, sys_data.gen, reserve_margin=1.05)
        safety_net_time_day = time.time() - t_repair_start

        fixed_status_rows.append(fixed_u_day.T.reshape(-1))

        repair_rows.append({
            "sample_idx": d,
            "day": train_days + 1 + d,
            "raw_shortage_cnt": raw_metrics["shortage_cnt"],
            "raw_overgen_cnt": raw_metrics["overgen_cnt"],
            "raw_transition_violate_cnt": raw_metrics["transition_violate_cnt"],
            "fixed_shortage_cnt": fixed_metrics["shortage_cnt"],
            "fixed_overgen_cnt": fixed_metrics["overgen_cnt"],
            "fixed_transition_violate_cnt": fixed_metrics["transition_violate_cnt"],
            "status_bits_changed": int(np.sum(np.abs(fixed_u_day - u_day))),
            "safety_net_time_sec": float(safety_net_time_day),
        })

        runtime_rows.append({
            "sample_idx": d,
            "day": train_days + 1 + d,
            "nn_inference_time_allocated_sec": float(nn_inference_time_per_day),
            "safety_net_time_sec": float(safety_net_time_day),
            "python_online_time_allocated_sec": float(nn_inference_time_per_day + safety_net_time_day),
            "status_bits_changed": int(np.sum(np.abs(fixed_u_day - u_day))),
            "raw_shortage_cnt": raw_metrics["shortage_cnt"],
            "raw_overgen_cnt": raw_metrics["overgen_cnt"],
            "raw_transition_violate_cnt": raw_metrics["transition_violate_cnt"],
            "fixed_shortage_cnt": fixed_metrics["shortage_cnt"],
            "fixed_overgen_cnt": fixed_metrics["overgen_cnt"],
            "fixed_transition_violate_cnt": fixed_metrics["transition_violate_cnt"],
        })

    df_u_fixed = pd.DataFrame(np.array(fixed_status_rows), columns=cols)
    df_u_fixed.insert(0, "Day", range(train_days + 1, train_days + 1 + len(df_u_fixed)))
    df_u_fixed.to_csv(pred_u_fixed_csv, index=False)

    safety_net_time_total = time.time() - t_safety_total_start
    python_online_time_total = nn_inference_time_total + safety_net_time_total

    runtime_summary = pd.DataFrame([{
        "num_test_days": int(len(u_pred)),
        "nn_inference_time_total_sec": float(nn_inference_time_total),
        "nn_inference_time_per_day_sec": float(nn_inference_time_per_day),
        "safety_net_time_total_sec": float(safety_net_time_total),
        "safety_net_time_per_day_sec": float(safety_net_time_total / max(1, len(u_pred))),
        "python_online_time_total_sec": float(python_online_time_total),
        "python_online_time_per_day_sec": float(python_online_time_total / max(1, len(u_pred))),
    }])

    torch.save(student_model.state_dict(), student_ckpt)
    pd.DataFrame(batch_logs).to_csv(os.path.join(log_dir, "dualhead_batch_logs.csv"), index=False)
    pd.DataFrame(epoch_logs).to_csv(os.path.join(log_dir, "dualhead_epoch_logs.csv"), index=False)
    pd.DataFrame(repair_rows).to_csv(os.path.join(log_dir, "safetynet_repair_logs.csv"), index=False)
    pd.DataFrame(runtime_rows).to_csv(os.path.join(log_dir, "python_day_runtime.csv"), index=False)
    runtime_summary.to_csv(os.path.join(log_dir, "python_runtime_summary.csv"), index=False)

    print("✅ Dual-head V7 MATLAB-aligned 模型、raw/fixed 预测和日志均已保存！")
    print(f"   权重: {student_ckpt}")
    print(f"   原始状态: {pred_u_raw_csv}")
    print(f"   修复状态: {pred_u_fixed_csv}")
    print(f"   代理出力: {pred_p_csv}")
    print(f"   逐日 Python 时间表: {os.path.join(log_dir, 'python_day_runtime.csv')}")
    print(f"   Python 时间汇总表: {os.path.join(log_dir, 'python_runtime_summary.csv')}")
    print(f"   日志目录: {log_dir}")


def parse_args():
    script_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(
        description="Accelerated IEEE-118 dual-head NTKAN with V7-equivalent training."
    )
    parser.add_argument(
        "--data-dir", type=Path, default=script_dir / "data"
    )
    parser.add_argument(
        "--output-dir", type=Path, default=script_dir / "output"
    )
    parser.add_argument(
        "--teacher-checkpoint",
        type=Path,
        default=script_dir / "pretrained" / "best_teacher_ieee118_hourly.pth",
    )
    parser.add_argument("--student-checkpoint", type=Path, default=None)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=250)
    parser.add_argument("--warmup-epochs", type=int, default=8)
    parser.add_argument("--physics-ramp-epochs", type=int, default=25)
    parser.add_argument("--force-retrain-student", action="store_true")
    parser.add_argument("--evaluate-only", action="store_true")
    parser.add_argument("--smoke-test", action="store_true")
    args = parser.parse_args()
    args.data_dir = args.data_dir.resolve()
    args.output_dir = args.output_dir.resolve()
    args.teacher_checkpoint = args.teacher_checkpoint.resolve()
    if args.student_checkpoint is None:
        args.student_checkpoint = args.output_dir / "student_ntkan_ieee118_hourly.pth"
    else:
        args.student_checkpoint = args.student_checkpoint.resolve()
    return args


def load_state_dict_file(path, device):
    try:
        checkpoint = torch.load(path, map_location=device, weights_only=True)
    except TypeError:
        checkpoint = torch.load(path, map_location=device)
    if isinstance(checkpoint, dict) and "model_state" in checkpoint:
        return checkpoint["model_state"]
    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        return checkpoint["model_state_dict"]
    return checkpoint


def overall_metrics(true, predicted, probability):
    true_bool = true.astype(bool)
    pred_bool = predicted.astype(bool)
    tp = int(np.sum(true_bool & pred_bool))
    tn = int(np.sum(~true_bool & ~pred_bool))
    fp = int(np.sum(~true_bool & pred_bool))
    fn = int(np.sum(true_bool & ~pred_bool))

    accuracy = (tp + tn) / (tp + tn + fp + fn)
    precision = tp / (tp + fp) if tp + fp else float("nan")
    recall = tp / (tp + fn) if tp + fn else float("nan")
    f1 = 2.0 * precision * recall / (precision + recall) if precision + recall else float("nan")
    clipped = np.clip(probability.astype(np.float64), 1.0e-7, 1.0 - 1.0e-7)
    target = true.astype(np.float64)
    bce = -np.mean(target * np.log(clipped) + (1.0 - target) * np.log(1.0 - clipped))
    return {
        "Accuracy": float(accuracy),
        "BCE": float(bce),
        "Precision": float(precision),
        "Recall": float(recall),
        "F1": float(f1),
    }


def mean_tensor(values):
    return float(torch.stack(values).mean().item())


def train_student_optimized(args, data, train_dataset, teacher, student, device):
    if args.student_checkpoint.exists() and not args.force_retrain_student:
        student.load_state_dict(load_state_dict_file(args.student_checkpoint, device))
        print(f"Loaded Student checkpoint: {args.student_checkpoint}")
        return []
    if args.evaluate_only:
        raise FileNotFoundError(
            f"--evaluate-only requires a Student checkpoint: {args.student_checkpoint}"
        )

    loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
    )
    optimizer = optim.Adam(student.parameters(), lr=0.002)
    kd_criterion = BinaryKnowledgeDistillationLoss(alpha=0.5, temperature=2.0)
    physics = DualHeadPhysicsLoss(data).to(device)
    ntk = RobustNTKGradientWeightingV2(device=device)
    shared_params = collect_shared_backbone_params(student)
    teacher.eval()
    for parameter in teacher.parameters():
        parameter.requires_grad = False

    epoch_logs = []
    print("\nTraining IEEE-118 dual-head NTKAN Student...")
    for epoch in range(args.epochs):
        if device.type == "cuda":
            torch.cuda.synchronize()
        epoch_start = time.perf_counter()
        student.train()
        scale = physics_schedule(
            epoch, args.warmup_epochs, args.physics_ramp_epochs
        )
        accumulated = {
            name: []
            for name in ("total", "kd", "reserve", "balance", "ramp", "minup", "switch")
        }

        for x_norm, y_true, x_raw in loader:
            x_norm = x_norm.to(device)
            y_true = y_true.to(device)
            x_raw = x_raw.to(device)
            optimizer.zero_grad(set_to_none=True)

            with torch.no_grad():
                teacher_logits = teacher(x_norm)
            student_logits, alpha_logits = student(x_norm)
            kd_loss, _, _ = kd_criterion(student_logits, teacher_logits, y_true)

            if scale > 0.0:
                u_probability = torch.sigmoid(student_logits / 2.0)
                alpha_probability = torch.sigmoid(alpha_logits / 2.0)
                physical = physics(u_probability, alpha_probability, x_raw)
                physical_losses = {
                    "reserve": physical["loss_reserve"],
                    "balance": physical["loss_balance"],
                    "ramp": physical["loss_ramp"],
                    "minup": physical["loss_minup"],
                    "switch": physical["loss_switch"],
                }
                weights, _ = ntk.compute_weights(
                    kd_loss, physical_losses, shared_params
                )
                physical_total = sum(
                    weights[name] * loss for name, loss in physical_losses.items()
                )
                total_loss = kd_loss + scale * physical_total
            else:
                physical_losses = {
                    name: torch.zeros((), device=device)
                    for name in ("reserve", "balance", "ramp", "minup", "switch")
                }
                total_loss = kd_loss

            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(student.parameters(), max_norm=1.0)
            optimizer.step()

            accumulated["total"].append(total_loss.detach())
            accumulated["kd"].append(kd_loss.detach())
            for name, loss in physical_losses.items():
                accumulated[name].append(loss.detach())

        if device.type == "cuda":
            torch.cuda.synchronize()
        row = {
            "epoch": epoch + 1,
            "physics_scale": scale,
            "loss_total": mean_tensor(accumulated["total"]),
            "loss_kd": mean_tensor(accumulated["kd"]),
            "loss_reserve": mean_tensor(accumulated["reserve"]),
            "loss_balance": mean_tensor(accumulated["balance"]),
            "loss_ramp": mean_tensor(accumulated["ramp"]),
            "loss_minup": mean_tensor(accumulated["minup"]),
            "loss_switch": mean_tensor(accumulated["switch"]),
            "epoch_seconds": time.perf_counter() - epoch_start,
        }
        epoch_logs.append(row)
        if epoch == 0 or (epoch + 1) % 10 == 0:
            print(
                f"Student epoch {epoch+1:03d}/{args.epochs} | "
                f"total={row['loss_total']:.6f} | kd={row['loss_kd']:.6f} | "
                f"scale={scale:.2f} | time={row['epoch_seconds']:.3f}s"
            )

    args.student_checkpoint.parent.mkdir(parents=True, exist_ok=True)
    torch.save(student.state_dict(), args.student_checkpoint)
    return epoch_logs


def evaluate_and_export_optimized(args, data, test_dataset, train_days, student, device):
    student.eval()
    test_x = test_dataset.tensors[0].to(device)
    true_flat = test_dataset.tensors[1].cpu().numpy().astype(np.int8)
    num_gen = data.num_gen

                                                                                  
    with torch.no_grad():
        student(test_x[: min(2, len(test_x))])
    if device.type == "cuda":
        torch.cuda.synchronize()
    inference_start = time.perf_counter()
    with torch.no_grad():
        u_logits, alpha_logits = student(test_x)
        probability_flat = torch.sigmoid(u_logits)
        alpha_probability = torch.sigmoid(alpha_logits)
        predicted_flat = (probability_flat > 0.5).to(torch.int8)
        batch = len(test_x)
        probability_3d = probability_flat.view(batch, num_gen, 24)
        alpha_3d = alpha_probability.view(batch, num_gen, 24)
        pmin = data.Pmin.view(1, num_gen, 1).to(device)
        pmax = data.Pmax.view(1, num_gen, 1).to(device)
        proxy_power = probability_3d * (pmin + alpha_3d * (pmax - pmin))
        probability = probability_flat.cpu().numpy()
        predicted = predicted_flat.cpu().numpy()
        proxy_power = proxy_power.cpu().numpy()
    if device.type == "cuda":
        torch.cuda.synchronize()
    inference_seconds = time.perf_counter() - inference_start

    raw_3d = predicted.reshape(-1, num_gen, 24)
    true_3d = true_flat.reshape(-1, num_gen, 24)
    probability_3d_np = probability.reshape(-1, num_gen, 24)
    load = test_dataset.tensors[2].cpu().numpy()
    fixed_3d = np.empty_like(raw_3d)
    repair_rows = []
    repair_start = time.perf_counter()
    for day_index in range(len(raw_3d)):
        raw_metrics = verify_schedule_matrix(raw_3d[day_index], load[day_index], data.gen)
        fixed_3d[day_index] = heuristic_safety_net_daily_switch(
            raw_3d[day_index], load[day_index], data.gen, data.price,
            reserve_margin=1.05, max_iter=20,
        )
        fixed_metrics = verify_schedule_matrix(fixed_3d[day_index], load[day_index], data.gen)
        repair_rows.append({
            "Day": train_days + day_index + 1,
            "ChangedBits": int(np.sum(raw_3d[day_index] != fixed_3d[day_index])),
            **{f"Raw_{key}": value for key, value in raw_metrics.items()},
            **{f"Fixed_{key}": value for key, value in fixed_metrics.items()},
        })
    repair_seconds = time.perf_counter() - repair_start

    metrics = overall_metrics(true_flat, predicted, probability)
    pd.DataFrame([metrics]).to_csv(args.output_dir / "metrics_summary.csv", index=False)
    columns = [f"Gen{g+1}_h{t+1}" for t in range(24) for g in range(num_gen)]
    days = np.arange(train_days + 1, train_days + 1 + len(raw_3d))
    exports = {
        "predicted_status_raw.csv": raw_3d.transpose(0, 2, 1).reshape(len(raw_3d), -1),
        "predicted_status_capacity_fixed.csv": fixed_3d.transpose(0, 2, 1).reshape(len(raw_3d), -1),
        "predicted_status_probability.csv": probability_3d_np.transpose(0, 2, 1).reshape(len(raw_3d), -1),
        "predicted_proxy_power.csv": proxy_power.transpose(0, 2, 1).reshape(len(raw_3d), -1),
        "ground_truth_status.csv": true_3d.transpose(0, 2, 1).reshape(len(raw_3d), -1),
    }
    for filename, values in exports.items():
        frame = pd.DataFrame(values, columns=columns)
        frame.insert(0, "Day", days)
        frame.to_csv(args.output_dir / filename, index=False)
    pd.DataFrame(repair_rows).to_csv(args.output_dir / "repair_log.csv", index=False)
    pd.DataFrame([{
        "TestDays": len(raw_3d),
        "NNInferenceTotalSeconds": inference_seconds,
        "NNInferencePerDaySeconds": inference_seconds / len(raw_3d),
        "RepairTotalSeconds": repair_seconds,
        "RepairPerDaySeconds": repair_seconds / len(raw_3d),
    }]).to_csv(args.output_dir / "runtime_summary.csv", index=False)
    print("\nOverall test metrics (online state 1 is positive):")
    print(pd.DataFrame([metrics]).to_string(index=False))


def smoke_test_optimized(data, train_dataset, teacher, student, device):
    x_norm, y_true, x_raw = (tensor[:2].to(device) for tensor in train_dataset.tensors)
    kd = BinaryKnowledgeDistillationLoss(alpha=0.5, temperature=2.0)
    physics = DualHeadPhysicsLoss(data).to(device)
    ntk = RobustNTKGradientWeightingV2(device=device)
    with torch.no_grad():
        teacher_logits = teacher(x_norm)
    u_logits, alpha_logits = student(x_norm)
    kd_loss, _, _ = kd(u_logits, teacher_logits, y_true)
    physical = physics(torch.sigmoid(u_logits / 2.0), torch.sigmoid(alpha_logits / 2.0), x_raw)
    losses = {
        "reserve": physical["loss_reserve"], "balance": physical["loss_balance"],
        "ramp": physical["loss_ramp"], "minup": physical["loss_minup"],
        "switch": physical["loss_switch"],
    }
    weights, _ = ntk.compute_weights(kd_loss, losses, collect_shared_backbone_params(student))
    total = kd_loss + sum(weights[name] * loss for name, loss in losses.items())
    total.backward()
    print(
        f"Smoke test passed: teacher={tuple(teacher_logits.shape)}, "
        f"student={tuple(u_logits.shape)}, loss={total.item():.6f}"
    )


def main():
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    data = PowerSystemData(args.data_dir)
    train_dataset, test_dataset, train_days = data.get_train_test_data(train_ratio=0.8)
    if data.num_gen != 54 or len(train_dataset) != 292 or len(test_dataset) != 73:
        raise ValueError(
            f"Unexpected IEEE-118 data: G={data.num_gen}, "
            f"train={len(train_dataset)}, test={len(test_dataset)}"
        )
    if not args.teacher_checkpoint.exists():
        raise FileNotFoundError(f"Teacher checkpoint not found: {args.teacher_checkpoint}")

    teacher = TeacherKAN([24, 128, 128, data.num_gen * 24]).to(device)
    teacher.load_state_dict(load_state_dict_file(args.teacher_checkpoint, device))
    print(f"Loaded fixed best Teacher: {args.teacher_checkpoint}")
    teacher.eval()
    for parameter in teacher.parameters():
        parameter.requires_grad = False
    student = DualHeadStudentMLP(24, 256, data.num_gen).to(device)
    print(
        f"Teacher parameters: {sum(p.numel() for p in teacher.parameters()):,} | "
        f"Student parameters: {sum(p.numel() for p in student.parameters()):,}"
    )

    if args.smoke_test:
        smoke_test_optimized(data, train_dataset, teacher, student, device)
        return

    logs = train_student_optimized(
        args, data, train_dataset, teacher, student, device
    )
    if logs:
        pd.DataFrame(logs).to_csv(args.output_dir / "student_training_log.csv", index=False)
    config = {
        key: str(value) if isinstance(value, Path) else value
        for key, value in vars(args).items()
    }
    with open(args.output_dir / "run_config.json", "w", encoding="utf-8") as file:
        json.dump(config, file, ensure_ascii=False, indent=2)
    evaluate_and_export_optimized(
        args, data, test_dataset, train_days, student, device
    )
    print(f"\nAll outputs saved to: {args.output_dir}")


if __name__ == "__main__":
    main()
