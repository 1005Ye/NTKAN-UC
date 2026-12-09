"""Conditional label-U power loss; no predicted-U or NTK reference coupling."""
import torch


def add_power_loss(base_loss,power_loss,weight):
    # Preserve grad=None and Adam state during the old lambda0 warmup.
    return base_loss if weight==0 else base_loss+weight*power_loss


def conditional_power_loss(alpha,truth,power_target,pmin,pmax):
    lower=torch.as_tensor(pmin,dtype=alpha.dtype,device=alpha.device)[None,:,None]
    upper=torch.as_tensor(pmax,dtype=alpha.dtype,device=alpha.device)[None,:,None]
    active=(truth>.5)&(upper>lower)
    conditional=truth*(lower+alpha*(upper-lower))
    error=(conditional-power_target)/upper.clamp_min(1.)
    count=active.sum()
    # An empty mask retains a graph-connected zero; no arbitrary alpha target.
    loss=(error.square()*active).sum()/count.clamp_min(1)
    return loss,count
