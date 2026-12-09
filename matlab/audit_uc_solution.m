function a = audit_uc_solution(c,D,U,P,S,o)
% Independent numeric checks, including all active branches and all hours.
% P=[] performs commitment-only checks (for a fixed-U infeasibility precheck).
o=uc_options(o); G=c.G; T=c.T;
prev=[c.u0,U(:,1:end-1)]; V=max(U-prev,0); W=max(prev-U,0);
a=struct();
a.IntegralityResidual=max(abs(U(:)-round(U(:))));
a.StatusBoundsViolation=max([0;-U(:);U(:)-1]);
a.ZeroCapacityViolation=max([0;reshape(U(c.pmax<=0,:),[],1)]);
a.SwitchViolation=max([0;sum(V+W,2)-o.max_switches]);
a.MinUpViolation=0; a.MinDownViolation=0; a.InitialDurationViolation=0;
for i=1:G
    remaining=max(0,(c.u0(i)*c.minup(i)+(1-c.u0(i))*c.mindown(i))-c.duration0(i));
    if remaining>0
        a.InitialDurationViolation=max(a.InitialDurationViolation, ...
            max(abs(U(i,1:min(T,remaining))-c.u0(i))));
    end
    for t=1:T
        e=min(T,t+c.minup(i)-1);
        a.MinUpViolation=max(a.MinUpViolation,(e-t+1)*V(i,t)-sum(U(i,t:e)));
        e=min(T,t+c.mindown(i)-1);
        a.MinDownViolation=max(a.MinDownViolation,(e-t+1)*W(i,t)-sum(1-U(i,t:e)));
    end
end
total=sum(D,1);
a.ReserveViolationMW=max([0,o.reserve_margin*total-c.pmax'*U]);
a.CommitmentValid=max([a.IntegralityResidual,a.StatusBoundsViolation, ...
    a.ZeroCapacityViolation,a.SwitchViolation,a.MinUpViolation, ...
    a.MinDownViolation,a.InitialDurationViolation])<=o.logic_tolerance ...
    && a.ReserveViolationMW<=o.mw_tolerance;
a.BalanceResidualMW=NaN; a.OutputViolationMW=NaN;
a.RampViolationMW=NaN; a.LineViolationMW=NaN;
a.ShedBoundsViolationMW=NaN; a.LoadShedMWh=NaN;
a.MaxLineUtilization=NaN; a.ModelFeasible=false; a.StrictFeasible=false;
if isempty(P), return; end
assert(all(isfinite([U(:);P(:);S(:)])),'Nonfinite candidate cannot be audited');
effective=D-S; PP=[c.p0,P(:,1:end-1)];
up=c.ru.*prev+c.su.*V; down=c.rd.*U+c.sd.*W;
flow=c.H*(c.C*P-effective);
a.BalanceResidualMW=max(abs(sum(P,1)-sum(effective,1)));
a.OutputViolationMW=max([0;reshape(c.pmin.*U-P,[],1);reshape(P-c.pmax.*U,[],1)]);
a.RampViolationMW=max([0;reshape(P-PP-up,[],1);reshape(PP-P-down,[],1)]);
a.LineViolationMW=max([0;reshape(abs(flow)-c.limit,[],1)]);
a.MaxLineUtilization=max(abs(flow)./c.limit,[],'all');
fraction=o.max_shed_fraction*double(o.allow_load_shedding);
a.ShedBoundsViolationMW=max([0;-S(:);reshape(S-fraction*max(D,0),[],1)]);
a.LoadShedMWh=sum(S,'all');
a.ModelFeasible=a.CommitmentValid && max([a.BalanceResidualMW, ...
    a.OutputViolationMW,a.RampViolationMW,a.LineViolationMW, ...
    a.ShedBoundsViolationMW])<=o.mw_tolerance;
a.StrictFeasible=a.ModelFeasible && max(abs(S),[],'all')<=o.mw_tolerance;
end
