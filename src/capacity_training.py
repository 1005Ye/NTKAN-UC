"""Binary-forward capacity training and fit-only hard-violation feedback.

The straight-through estimator (STE) uses thresholded commitment in the forward
pass and the identity derivative with respect to probabilities in backward.
This surrogate derivative is not the derivative of the hard threshold and is
not an exact NTK. A guard band is a training target only: reported violations
always use the original reserve requirement, minimum output limit and tolerance.
"""
from dataclasses import dataclass, field

import numpy as np
import torch


def hard_capacity_losses(probability, load, pmin, pmax, reserve=1.05,
                         guard_ratio=0.02, tolerance=1e-6):
    """Return ``(losses, audit)`` for probability[B,G,H] and load[B,H].

    Each loss averages the worst normalized hourly deficit of each day. This
    reduction gives a small number of violating hours a training signal instead
    of diluting them across all generators and hours. The supplied physical
    arrays should retain their original float64 precision; the detached audit
    preserves it even when network probabilities are float32.
    """
    if probability.ndim != 3:
        raise ValueError('probability must have shape [batch, generators, hours]')
    if not 0 <= guard_ratio < 1:
        raise ValueError('guard_ratio must be in [0, 1)')
    device, dtype = probability.device, probability.dtype
    demand64 = torch.as_tensor(load, device=device, dtype=torch.float64)
    lower64 = torch.as_tensor(pmin, device=device, dtype=torch.float64)
    upper64 = torch.as_tensor(pmax, device=device, dtype=torch.float64)
    if demand64.shape != (probability.shape[0], probability.shape[2]):
        raise ValueError('load must have shape [batch, hours]')
    if lower64.shape != (probability.shape[1],) or upper64.shape != lower64.shape:
        raise ValueError('pmin and pmax must have one value per generator')
    if bool((demand64 <= 0).any()):
        raise ValueError('load must be positive for normalized capacity losses')

    binary = (probability >= 0.5).to(dtype)
    commitment = probability + (binary - probability).detach()
    demand = demand64.to(dtype)
    lower, upper = lower64.to(dtype), upper64.to(dtype)
    available = torch.einsum('g,bgh->bh', upper, commitment)
    minimum = torch.einsum('g,bgh->bh', lower, commitment)
    reserve_deficit = torch.relu(((reserve + guard_ratio) * demand - available) / demand)
    minimum_excess = torch.relu((minimum - (1 - guard_ratio) * demand) / demand)
    losses = {
        'reserve': reserve_deficit.amax(dim=1).mean(),
        'overgen': minimum_excess.amax(dim=1).mean(),
    }

    with torch.no_grad():
        hard = binary.to(torch.float64)
        shortage = torch.relu(reserve * demand64 - torch.einsum('g,bgh->bh', upper64, hard))
        overgeneration = torch.relu(torch.einsum('g,bgh->bh', lower64, hard) - demand64)
        reserve_hours = shortage > tolerance
        overgen_hours = overgeneration > tolerance
        reserve_days = reserve_hours.any(dim=1)
        overgen_days = overgen_hours.any(dim=1)
        audit = {
            'reserve_day_violations': reserve_days,
            'overgen_day_violations': overgen_days,
            'reserve_day_rate': reserve_days.double().mean(),
            'overgen_day_rate': overgen_days.double().mean(),
            'reserve_hour_rate': reserve_hours.double().mean(),
            'overgen_hour_rate': overgen_hours.double().mean(),
            'max_reserve_shortage_mw': shortage.amax(),
            'max_minimum_overgeneration_mw': overgeneration.amax(),
        }
    return losses, audit


@dataclass
class FitCapacityFeedback:
    """Bounded accumulated gains driven only by actual fitting-day violations.

    Update once per scheduled full-fit scan, never per validation call. Each
    scan adds ``true_day_rate / target_rate`` to its constraint's gain, bounded
    by ``max_gain``. There is no update for a zero violation rate and no guard
    deficit in the controller. Multipliers start at one and never decrease.
    """
    fit_end: int = 234
    target_rate: float = 0.05
    max_gain: float = 20.0
    enabled: bool = True
    gains: dict = field(default_factory=lambda: {'reserve': 1.0, 'overgen': 1.0})
    updates: int = 0

    def __post_init__(self):
        if self.fit_end < 1 or not 0 < self.target_rate <= 1 or self.max_gain < 1:
            raise ValueError('invalid fit_end, target_rate or max_gain')

    def update(self, day_ids, audit):
        """Accumulate gains from masks produced by ``hard_capacity_losses``."""
        if torch.is_tensor(day_ids):
            day_ids = day_ids.detach().cpu().numpy()
        days = np.asarray(day_ids)
        if (days.ndim != 1 or not days.size or not np.isfinite(days).all()
                or np.any(days != np.floor(days))
                or np.any(days < 1) or np.any(days > self.fit_end)):
            raise ValueError(f'feedback accepts fitting days 1..{self.fit_end} only')
        rates = {}
        for name in ('reserve', 'overgen'):
            mask = torch.as_tensor(audit[f'{name}_day_violations'])
            if mask.ndim != 1 or len(mask) != len(days) or mask.dtype != torch.bool:
                raise ValueError('feedback requires one boolean violation flag per fitting day')
            rates[name] = float(mask.double().mean())
        if not self.enabled:
            return dict(self.gains)
        for name, rate in rates.items():
            self.gains[name] = min(self.max_gain, self.gains[name] + rate / self.target_rate)
        self.updates += 1
        return dict(self.gains)
