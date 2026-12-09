"""UC residuals and empirical residual-NTK weighting.

Residual vectors are normalized so sum(r**2) is the corresponding mean
squared dimensionless violation. See docs/方法与评价口径.md for equations,
initial/terminal conditions, and the scope of the kernel calculation.
"""
from __future__ import annotations

import math
from typing import Iterable, Mapping

import torch
from torch import nn
from torch.nn import functional as F


def normalized_residual(value: torch.Tensor) -> torch.Tensor:
    """Return a flat vector whose squared norm equals mean(value**2)."""
    return value.reshape(-1) / math.sqrt(max(value.numel(), 1))


class PhysicsLoss(nn.Module):
    """Continuous UC violations, exact in meaning at binary commitment.

    Initial status/power are values immediately before the horizon. Missing
    elapsed up/down time means that initial obligations were already met.
    At the terminal boundary the required on/off window is truncated; no
    unmodelled next-day state is assumed. Set max_switches=None to omit the
    extra daily switching restriction from both training and dispatch.
    """

    def __init__(
        self, params: Mapping[str, torch.Tensor], reserve_margin: float = 1.05,
        max_switches: int | None = 1, initial_status=0, initial_power=0,
        initial_up_time=None, initial_down_time=None,
        include_initial_switch: bool = True,
    ):
        super().__init__()
        self.reserve_margin = float(reserve_margin)
        self.max_switches = None if max_switches is None or max_switches < 0 else max_switches
        self.include_initial_switch = include_initial_switch
        required = ("Pmin", "Pmax", "RampUp", "RampDown", "StartRamp",
                    "ShutRamp", "min_up", "min_down")
        for name in required:
            value = torch.as_tensor(params[name], dtype=torch.float32).flatten()
            self.register_buffer(name, value)
        self.generators = self.Pmax.numel()
        if any(getattr(self, k).numel() != self.generators for k in required):
            raise ValueError("UC parameter vectors must have equal length")
        if torch.any(self.Pmin < 0) or torch.any(self.Pmax < self.Pmin):
            raise ValueError("Require 0 <= Pmin <= Pmax")
        for name in ("min_up", "min_down"):
            duration = getattr(self, name)
            if torch.any(duration < 1) or not torch.equal(duration, duration.round()):
                raise ValueError(f"{name} must contain positive integer hours")
        for name in ("RampUp", "RampDown", "StartRamp", "ShutRamp"):
            if torch.any(getattr(self, name) < 0):
                raise ValueError(f"{name} must be nonnegative")
        for name, value in (("initial_status", initial_status),
                            ("initial_power", initial_power)):
            tensor = torch.as_tensor(value, dtype=torch.float32).flatten()
            if tensor.numel() == 1:
                tensor = tensor.expand(self.generators).clone()
            if tensor.numel() != self.generators:
                raise ValueError(f"{name} must be scalar or one value per unit")
            self.register_buffer(name, tensor)
        if torch.any((self.initial_status != 0) & (self.initial_status != 1)):
            raise ValueError("initial_status must be binary")
        for name, value, duration in (
            ("initial_up_time", initial_up_time, self.min_up),
            ("initial_down_time", initial_down_time, self.min_down),
        ):
            tensor = duration.clone() if value is None else torch.as_tensor(value, dtype=torch.float32).flatten()
            if tensor.numel() == 1:
                tensor = tensor.expand(self.generators).clone()
            if tensor.numel() != self.generators or torch.any(tensor < 0):
                raise ValueError(f"{name} must be nonnegative hours per unit")
            self.register_buffer(name, tensor)

    def proxy_power(self, u: torch.Tensor, alpha: torch.Tensor) -> torch.Tensor:
        pmin, pmax = self.Pmin[None, :, None], self.Pmax[None, :, None]
        return u * (pmin + alpha * (pmax - pmin))

    @staticmethod
    def _duration_violation(status, transition, durations):
        """k_t start_t <= sum(status_t:status_t+k_t), k_t=min(k,H-t)."""
        hours = status.shape[-1]
        result = []
        for duration in torch.unique(durations).tolist():
            mask = durations == duration
            selected = status[:, mask, :]
            changes = transition[:, mask, :]
            # Prefix sums avoid a Python loop over generators or windows.
            prefix = F.pad(selected.cumsum(-1), (1, 0))
            start = torch.arange(hours, device=status.device)
            end = (start + int(duration)).clamp(max=hours)
            span = (end - start).to(status.dtype)
            window = prefix[..., end] - prefix[..., start]
            result.append(F.relu(changes - window / span).reshape(-1))
        return torch.cat(result)

    def forward(self, u: torch.Tensor, alpha: torch.Tensor | None,
                load: torch.Tensor, *, initial=None) -> dict[str, torch.Tensor]:
        """Use the supplied sample-aligned [B,G] (or shared [G]) history.

        Constructor buffers retain the fixed-boundary API for old experiments.
        Daily histories are supplied with the same indices as the load batch;
        they are observations before the horizon, not previous batch outputs.
        """
        if u.ndim != 3 or u.shape[1] != self.generators or load.shape != (u.shape[0], u.shape[2]):
            raise ValueError("Expected u[B,G,H] and load[B,H]")
        history = {}
        for name in ('initial_status', 'initial_power', 'initial_up_time', 'initial_down_time'):
            value = getattr(self, name) if initial is None else initial.get(name, getattr(self, name))
            value = torch.as_tensor(value, dtype=u.dtype, device=u.device)
            if value.shape == (self.generators,):
                value = value.unsqueeze(0).expand(u.shape[0], -1)
            if value.shape != u.shape[:2]:
                raise ValueError(f'{name} must have shape [G] or [B,G] matching u')
            history[name] = value
        initial_status = history['initial_status']
        previous = torch.cat((initial_status[..., None], u[..., :-1]), dim=-1)
        startup, shutdown = F.relu(u - previous), F.relu(previous - u)
        demand_scale = load.detach().abs().clamp_min(1.0)
        upper = (u * self.Pmax[None, :, None]).sum(1)
        lower = (u * self.Pmin[None, :, None]).sum(1)
        result = {
            "reserve": normalized_residual(F.relu(self.reserve_margin * load - upper) / demand_scale),
            "overgen": normalized_residual(F.relu(lower - load) / demand_scale),
        }
        up = self._duration_violation(u, startup, self.min_up)
        down = self._duration_violation(1 - u, shutdown, self.min_down)
        # Outstanding obligations inherited from periods before this horizon.
        hour = torch.arange(u.shape[-1], device=u.device)[None, None, :]
        up_remaining = (self.min_up[None, :] - history['initial_up_time']).clamp_min(0)
        down_remaining = (self.min_down[None, :] - history['initial_down_time']).clamp_min(0)
        up_mask = (hour < up_remaining[..., None]) & (initial_status[..., None] > 0)
        down_mask = (hour < down_remaining[..., None]) & (initial_status[..., None] == 0)
        if bool(up_mask.any()):
            up = torch.cat((up, (1 - u)[up_mask]))
        if bool(down_mask.any()):
            down = torch.cat((down, u[down_mask]))
        result["minup"] = normalized_residual(up)
        result["mindown"] = normalized_residual(down)
        if self.max_switches is not None:
            begin = 0 if self.include_initial_switch else 1
            transitions = (startup + shutdown)[..., begin:].sum(-1)
            result["switch"] = normalized_residual(F.relu(transitions - self.max_switches))
        # Zero-capacity unavailable units may not be committed.
        unavailable = self.Pmax <= 0
        if bool(unavailable.any()):
            result["availability"] = normalized_residual(u[:, unavailable, :])
        if alpha is not None:
            if alpha.shape != u.shape:
                raise ValueError("alpha must have the same shape as u")
            p = self.proxy_power(u, alpha)
            result["balance"] = normalized_residual((p.sum(1) - load) / demand_scale)
            p_previous = torch.cat((history['initial_power'][..., None], p[..., :-1]), dim=-1)
            change = p - p_previous
            up_limit = self.RampUp[None, :, None] * previous + self.StartRamp[None, :, None] * startup
            down_limit = self.RampDown[None, :, None] * u + self.ShutRamp[None, :, None] * shutdown
            scale = self.Pmax[None, :, None].clamp_min(1.0)
            violations = torch.cat((F.relu(change - up_limit) / scale,
                                    F.relu(-change - down_limit) / scale), dim=-1)
            result["ramp"] = normalized_residual(violations)
        return result


def residual_ntk_trace(residual: torch.Tensor, parameters: Iterable[torch.Tensor],
                       probes: int = 1, generator: torch.Generator | None = None,
                       probe_vectors: torch.Tensor | None = None) -> torch.Tensor:
    """Estimate tr(J_r J_r^T)=E_v ||J_r^T v||² by Rademacher VJPs.

    No squared-loss gradient is substituted for the output Jacobian. Optional
    probe_vectors is for deterministic validation and must be [probes,N].
    Retain the graph for the subsequent optimizer backward; don't accumulate
    parameter .grad or differentiate through the weight update.
    """
    values = residual.reshape(-1)
    parameters = [p for p in parameters if p.requires_grad]
    if probes < 1:
        raise ValueError("probes must be positive")
    if not bool(torch.isfinite(values).all()):
        raise FloatingPointError("Non-finite residual supplied to NTK trace")
    zero = values.new_zeros(())
    if not values.requires_grad or not parameters or values.numel() == 0:
        return zero
    if probe_vectors is not None:
        if probe_vectors.ndim != 2 or probe_vectors.shape[1] != values.numel():
            raise ValueError("probe_vectors must have shape [M,residual.numel()]")
        probes = probe_vectors.shape[0]
    estimates = []
    for probe in range(probes):
        if probe_vectors is None:
            # A private CPU generator keeps probes independent of dropout/data RNG.
            signs = torch.randint(0, 2, (values.numel(),), generator=generator,
                                  device="cpu", dtype=torch.int64)
            vector = (2 * signs - 1).to(device=values.device, dtype=values.dtype)
        else:
            vector = probe_vectors[probe].to(device=values.device, dtype=values.dtype)
        grads = torch.autograd.grad(values, parameters, grad_outputs=vector,
                                    retain_graph=True, create_graph=False, allow_unused=True)
        squared_norm = sum((g.detach().square().sum() for g in grads if g is not None), zero)
        if not bool(torch.isfinite(squared_norm)):
            raise FloatingPointError("Non-finite empirical NTK trace")
        estimates.append(squared_norm)
    return torch.stack(estimates).mean().detach()


def squared_loss_gradient_norm(residual, parameters):
    if not residual.requires_grad:
        return residual.new_zeros(())
    grads = torch.autograd.grad(residual.square().sum(), parameters,
                                retain_graph=True, create_graph=False, allow_unused=True)
    norm = sum((g.detach().square().sum() for g in grads if g is not None), residual.new_zeros(()))
    return norm.sqrt()


class AdaptiveWeights:
    """Task-referenced NTK trace or actual-loss gradient balancing.

    For ntk, lambda_m targets trace(K_task)/trace(K_m). This equals
    all-term sum-trace weighting after a common rescaling setting the task
    weight to one. EMA and clipping stabilize noisy trace estimates. Fixed
    and gradient modes are explicit ablations, not relabeled NTK methods.

    ntk_ema is a separate stabilization candidate: smooth each kernel trace
    BEFORE taking the ratio, then apply the same target clipping and weight
    EMA. Trace EMA starts from the first positive active estimate, not zero.
    A dormant physical term freezes its trace and weight rather than decaying
    its trace toward zero while its constraint is already satisfied. Task trace
    updates require a positive current trace and active task residual; physical
    trace/weight updates additionally require a positive current physical trace
    and active physical residual. A near-zero probe estimate is not proof that
    the entire residual Jacobian is zero.
    """

    def __init__(self, mode="ntk", probes=1, update_every=10, ema=0.9,
                 minimum=0.05, maximum=500.0, seed=2026, floor=1e-12,
                 fixed_weights: Mapping[str, float] | None = None,
                 trace_ema=0.9, trace_epsilon=1e-12):
        if mode not in {"ntk", "ntk_ema", "gradient", "fixed"}:
            raise ValueError("mode must be ntk, ntk_ema, gradient, or fixed")
        if update_every < 1 or probes < 1 or not 0 <= ema < 1 or not 0 < minimum <= maximum:
            raise ValueError("Invalid weighting hyperparameters")
        if not 0 <= trace_ema < 1 or not math.isfinite(trace_epsilon) or trace_epsilon <= 0:
            raise ValueError("Require 0 <= trace_ema < 1 and finite trace_epsilon > 0")
        self.mode, self.probes, self.update_every = mode, probes, update_every
        self.ema, self.minimum, self.maximum, self.floor = ema, minimum, maximum, floor
        self.trace_ema, self.trace_epsilon = float(trace_ema), float(trace_epsilon)
        self.task_trace_ema: float | None = None
        self.physical_trace_ema: dict[str, float] = {}
        self.fixed_weights = dict(fixed_weights or {})
        self.weights: dict[str, float] = {}
        self.step = 0
        self.generator = torch.Generator(device="cpu").manual_seed(seed)
        self.last_records: list[dict] = []
        self.history: list[dict] = []

    def compute(self, task_residual, physical_residuals, shared_parameters):
        parameters = [p for p in shared_parameters if p.requires_grad]
        if not parameters and self.mode != "fixed":
            raise ValueError("No trainable shared parameters for adaptive weights")
        for name in physical_residuals:
            self.weights.setdefault(name, float(self.fixed_weights.get(name, 1.0)))
        refresh = self.step % self.update_every == 0
        records = []
        reference = None
        task_trace_updated = False
        task_residual_active = (bool(task_residual.detach().ne(0).any())
                                if self.mode == "ntk_ema" and refresh else True)
        if refresh and self.mode != "fixed" and physical_residuals:
            reference = self._stat(task_residual, parameters)
            if not bool(torch.isfinite(reference)):
                raise FloatingPointError("Non-finite task weighting statistic")
            if self.mode == "ntk_ema" and bool(reference > self.floor) and task_residual_active:
                self.task_trace_ema = self._smooth_trace(self.task_trace_ema, float(reference))
                task_trace_updated = True
        for name, residual in physical_residuals.items():
            if not bool(torch.isfinite(residual).all()):
                raise FloatingPointError(f"Non-finite physical residual: {name}")
            statistic, inactive = None, False
            target, trace_updated, weight_updated = None, False, False
            inactive_reason = ""
            if reference is not None:
                statistic = self._stat(residual, parameters)
                if not bool(torch.isfinite(statistic)):
                    raise FloatingPointError(f"Non-finite weighting statistic: {name}")
                inactive = bool(statistic <= self.floor or reference <= self.floor)
                if inactive:
                    inactive_reason = ("task_stat_near_zero" if bool(reference <= self.floor)
                                       else "physical_stat_near_zero")
                if self.mode == "ntk_ema":
                    if not task_residual_active:
                        inactive, inactive_reason = True, "task_residual_zero"
                    elif not bool(residual.detach().ne(0).any()):
                        inactive, inactive_reason = True, "physical_residual_zero"
                # A zero Jacobian has no trainable direction: retain, don't inflate.
                if not inactive:
                    if self.mode == "ntk_ema":
                        self.physical_trace_ema[name] = self._smooth_trace(
                            self.physical_trace_ema.get(name), float(statistic))
                        trace_updated = True
                        ratio = self.task_trace_ema / (self.physical_trace_ema[name] + self.trace_epsilon)
                    else:
                        # Preserve the legacy tensor division and numeric order.
                        ratio = float(reference / statistic)
                    target = max(self.minimum, min(self.maximum, ratio))
                    self.weights[name] = self.ema * self.weights[name] + (1 - self.ema) * target
                    weight_updated = True
            records.append({"step": self.step, "term": name, "mode": self.mode,
                            "refreshed": bool(reference is not None),
                            "task_stat": float(reference) if reference is not None else None,
                            "physical_stat": float(statistic) if statistic is not None else None,
                            "weight": self.weights[name], "inactive": inactive,
                            "inactive_reason": inactive_reason,
                            "task_trace_ema": self.task_trace_ema if self.mode == "ntk_ema" else None,
                            "physical_trace_ema": self.physical_trace_ema.get(name) if self.mode == "ntk_ema" else None,
                            "task_trace_updated": task_trace_updated,
                            "physical_trace_updated": trace_updated,
                            "target_weight": target, "weight_updated": weight_updated,
                            "raw_loss": float(residual.detach().square().sum())})
        self.last_records = records
        if refresh:
            self.history.extend(records)
        self.step += 1
        return {name: task_residual.new_tensor(self.weights[name]).detach()
                for name in physical_residuals}

    def _stat(self, residual, parameters):
        if self.mode in ("ntk", "ntk_ema"):
            return residual_ntk_trace(residual, parameters, self.probes, self.generator)
        return squared_loss_gradient_norm(residual, parameters)

    def _smooth_trace(self, previous, current):
        return current if previous is None else self.trace_ema * previous + (1 - self.trace_ema) * current

    def state_dict(self):
        state = {"step": self.step, "weights": dict(self.weights),
                 "probe_rng": self.generator.get_state()}
        if self.mode == "ntk_ema":
            state["trace_state"] = dict(mode=self.mode, beta=self.trace_ema, epsilon=self.trace_epsilon,
                                        task=self.task_trace_ema, physical=dict(self.physical_trace_ema))
        return state

    def load_state_dict(self, state):
        trace = state.get("trace_state")
        if self.mode == "ntk_ema":
            if trace is None or trace.get("mode") != self.mode:
                raise ValueError("ntk_ema state requires its saved trace EMA history")
            if trace["beta"] != self.trace_ema or trace["epsilon"] != self.trace_epsilon:
                raise ValueError("Trace smoothing configuration differs from saved state")
            self.task_trace_ema = None if trace["task"] is None else float(trace["task"])
            self.physical_trace_ema = {k:float(v) for k,v in trace["physical"].items()}
        elif trace is not None:
            raise ValueError("Cannot load smoothed NTK history into a different weighting mode")
        self.step = int(state["step"])
        self.weights = {k: float(v) for k, v in state["weights"].items()}
        self.generator.set_state(state["probe_rng"].cpu())
