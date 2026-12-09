"""Single-transition commitment parameterization with the original dual-head trunk.

The network predicts the time of at most one change from the observed initial
state. Cumulative transition probabilities are the status output itself; no
schedule is thresholded, repaired, projected or optimized inside this module.
Thus a 0.5 threshold has the same raw meaning as the existing evaluation, while
the new output family satisfies the one-switch temporal rules by construction.
Capacity, ramping, power balance and lines are NOT certified by this head.
"""
from __future__ import annotations

import torch
from torch import nn

from models import DualHeadStudent


class StructuredDualHeadStudent(nn.Module):
    """Known initial state plus a categorical change time, including no change.

    ``switch_head`` emits G*(H+1) scores. Class t=0,...,H-1 changes the status
    at that zero-based hour; class H retains the observed status all day.
    Prohibited early changes receive zero probability. For initial state 0,
    p(on at t) is the transition CDF; for initial state 1 it is its complement.
    This is exact for the project's max_switches=1 and truncated terminal
    minimum-duration convention. It is not a general multi-transition decoder.

    The original backbone and dispatch head are reused without structural
    changes. All history is supplied explicitly; labels are never accepted.
    """

    def __init__(self, input_dim, hidden_dim, num_gen, hours, params):
        super().__init__()
        self.num_gen, self.hours = int(num_gen), int(hours)
        if self.num_gen < 1 or self.hours < 1:
            raise ValueError('Require positive generator count and horizon')
        original = DualHeadStudent(input_dim, hidden_dim, num_gen, hours)
        self.backbone, self.dispatch_head = original.backbone, original.dispatch_head
        self.switch_head = nn.Linear(hidden_dim, self.num_gen * (self.hours + 1))
        for name in ('Pmax', 'min_up', 'min_down'):
            value = torch.as_tensor(params[name], dtype=torch.float32).reshape(-1)
            if value.numel() != self.num_gen or not bool(torch.isfinite(value).all()):
                raise ValueError(f'{name} must contain one finite value per generator')
            if name == 'Pmax':
                if bool((value < 0).any()):
                    raise ValueError('Pmax must be nonnegative')
            elif bool((value < 1).any()) or not torch.equal(value, value.round()):
                raise ValueError(f'{name} must contain positive integer hours')
            self.register_buffer(name, value)

    def _history(self, initial, batch, device, dtype):
        values = {}
        for key in ('initial_status', 'initial_up_time', 'initial_down_time'):
            value = torch.as_tensor(initial[key], device=device, dtype=dtype)
            if value.shape == (self.num_gen,):
                value = value[None].expand(batch, -1)
            if value.shape != (batch, self.num_gen):
                raise ValueError(f'{key} must have shape [G] or [B,G]')
            if not bool(torch.isfinite(value).all()) or bool((value < 0).any()):
                raise ValueError(f'{key} must be finite and nonnegative')
            if key == 'initial_status':
                if not bool(((value == 0) | (value == 1)).all()):
                    raise ValueError('initial_status must be binary')
            elif not torch.equal(value, value.round()):
                raise ValueError(f'{key} must contain integer elapsed hours')
            values[key] = value.detach()
        return values

    def status_from_scores(self, scores, initial):
        """Return differentiable output details from [B,G,H+1] head scores.

        Prefix/suffix logsumexp computes log(CDF/(1-CDF)) stably without
        subtracting rounded probabilities. Finite clipping only affects forced
        or saturated outputs; monotonicity and the binary threshold are intact.
        Gradients through the allowed softmax paths are ordinary exact autograd,
        not a straight-through approximation.
        """
        if scores.ndim != 3 or scores.shape[1:] != (self.num_gen, self.hours + 1):
            raise ValueError('Expected transition scores [B,G,H+1]')
        history = self._history(initial, len(scores), scores.device, scores.dtype)
        status = history['initial_status']
        elapsed = torch.where(status.bool(), history['initial_up_time'], history['initial_down_time'])
        required = torch.where(status.bool(), self.min_up[None], self.min_down[None]).to(scores)
        remaining = (required - elapsed).clamp_min(0)
        hours = torch.arange(self.hours + 1, device=scores.device)
        legal = (hours[None, None] >= remaining[..., None]) | (hours[None, None] == self.hours)
        # A finite sentinel avoids undefined gradients from logcumsumexp over an
        # all-negative-infinity prefix. Its softmax mass underflows exactly to 0.
        sentinel = torch.finfo(scores.dtype).min / 4
        masked = scores.masked_fill(~legal, sentinel)
        log_prefix = torch.logcumsumexp(masked, -1)[..., :-1]
        log_suffix = torch.logcumsumexp(masked.flip(-1), -1).flip(-1)[..., 1:]
        transition_log_odds = log_prefix - log_suffix
        logits = (1 - 2 * status[..., None]) * transition_log_odds
        logits = logits.clamp(-20., 20.)
        available = self.Pmax > 1e-6  # same unavailable threshold as the raw audit
        if bool(((~available[None]) & status.bool() & (remaining > 0)).any()):
            raise ValueError('Unavailable online unit has an inconsistent outstanding up-time obligation')
        logits = torch.where(available[None, :, None], logits, logits.new_full((), -20.))
        return dict(logits=logits.reshape(len(scores), -1),
                    switch_logits=masked,
                    switch_probabilities=torch.softmax(masked, -1),
                    status_probabilities=torch.sigmoid(logits),
                    legal_transition_mask=legal)

    def forward_details(self, x, initial):
        features = self.backbone(x)
        scores = self.switch_head(features).reshape(-1, self.num_gen, self.hours + 1)
        output = self.status_from_scores(scores, initial)
        output['dispatch'] = self.dispatch_head(features)
        return output

    def forward(self, x, initial):
        output = self.forward_details(x, initial)
        return output['logits'], output['dispatch']


# Short name for experiment scripts; both names denote the same new architecture.
StructuredStudent = StructuredDualHeadStudent
