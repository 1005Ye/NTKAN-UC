"""Zero local-history residual with the original independent dual readouts."""
import torch
from torch import nn
from torch.nn import functional as F
from structured_model import StructuredDualHeadStudent


class LocalResidualBackbone(nn.Module):
    def __init__(self,global_mlp,hidden_dim,num_gen,hours):
        super().__init__()
        self.global_mlp=global_mlp
        self.num_gen,self.hours=int(num_gen),int(hours)
        # Constructing zeros consumes no random draws. Both heads share S.
        self.local_projection=nn.Parameter(torch.zeros(hidden_dim,4))

    def local_context(self,x):
        if x.ndim!=2 or x.shape[1]!=self.hours+4*self.num_gen:
            raise ValueError('Expected unchanged horizon+four initial-state blocks')
        return x[:,self.hours:].reshape(len(x),4,self.num_gen).transpose(1,2)

    def forward(self,x):
        return self.global_mlp(x),F.linear(self.local_context(x),self.local_projection)


class LocalResidualStudent(StructuredDualHeadStudent):
    def __init__(self,input_dim,hidden_dim,num_gen,hours,params):
        if input_dim!=hours+4*num_gen:raise ValueError('Require unchanged load+daily-initial input')
        super().__init__(input_dim,hidden_dim,num_gen,hours,params)
        self.hidden_dim=hidden_dim
        rng=torch.get_rng_state().clone()
        self.backbone=LocalResidualBackbone(self.backbone,hidden_dim,num_gen,hours)
        assert torch.equal(rng,torch.get_rng_state())

    def forward_details(self,x,initial):
        global_features,local=self.backbone(x)
        # Preserve the original matrix multiplication and add its local term;
        # this is algebraically W_g(global+S*local_context)+b_g.
        scores=self.switch_head(global_features).reshape(-1,self.num_gen,self.hours+1)
        weight=self.switch_head.weight.reshape(self.num_gen,self.hours+1,self.hidden_dim)
        scores=scores+torch.einsum('bgh,gkh->bgk',local,weight)
        output=self.status_from_scores(scores,initial)
        power=self.dispatch_head(global_features).reshape(-1,self.num_gen,self.hours)
        weight=self.dispatch_head.weight.reshape(self.num_gen,self.hours,self.hidden_dim)
        power=power+torch.einsum('bgh,gkh->bgk',local,weight)
        output['dispatch']=power.reshape(len(x),-1)
        return output
