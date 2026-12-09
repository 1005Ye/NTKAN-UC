function [r,sol,meta] = solve_fixed_native(c,D,candidate,options)
% Isolated engineering candidate; never called by existing official queues.
o=uc_options(options);wall=tic;build=tic;
assert(~o.allow_load_shedding,'This candidate matches strict no-shedding fixed-U runs only');
assert(isequal(size(candidate),[c.G,c.T]) && all(ismember(candidate(:),[0,1])));
assert(isequal(size(D),[c.B,c.T]) && all(isfinite(D(:))) && all(sum(D,1)>=0));
r=empty_record();sol=struct('U',[],'P',[],'Shed',[],'Flow',[]);meta=struct();
a=audit_uc_solution(c,D,candidate,[],[],o);r=attach(r,a);
if ~a.CommitmentValid
    r.Status="FIXED_COMMITMENT_INFEASIBLE";r.BuildSeconds=toc(build);r.TotalDispatchSeconds=toc(wall);return;
end
[model,meta]=native_fixed_model(c,D,double(candidate));
params=struct('OutputFlag',o.verbose,'TimeLimit',o.time_limit,'MIPGap',o.mip_gap, ...
    'Threads',o.threads,'Seed',o.seed,'FeasibilityTol',1e-6,'IntFeasTol',1e-6);
r.BuildSeconds=toc(build);clock=tic;result=gurobi(model,params);r.SolveSeconds=toc(clock);
r.Status=string(result.status);
if isfield(result,'runtime'),r.SolverSeconds=result.runtime;end
if isfield(result,'mipgap'),r.SolverReportedMIPGap=result.mipgap;end
if isfield(result,'objbound'),r.ObjectiveBound=result.objbound;end
audit=tic;r.HasIncumbent=isfield(result,'x') && all(isfinite(result.x));
if r.HasIncumbent
    assert(numel(result.x)==c.G*c.T);
    U=double(candidate);P=reshape(result.x,c.G,c.T);S=zeros(c.B,c.T);
    r=attach(r,audit_uc_solution(c,D,U,P,S,o));
    previous=[c.u0,U(:,1:end-1)];V=max(U-previous,0);W=max(previous-U,0);
    r.EnergyCost=sum(c.a.*P.^2+c.b.*P+c.c.*U,'all');
    r.SwitchCost=sum(c.startup.*V+c.shutdown.*W,'all');r.ShedPenalty=0;
    r.Objective=r.EnergyCost+r.SwitchCost;r.SolverObjective=result.objval;
    r.ObjectiveConsistencyError=abs(r.Objective-r.SolverObjective);
    if isfinite(r.ObjectiveBound)
        r.ActualRelativeGap=abs(r.Objective-r.ObjectiveBound)/max(abs(r.Objective),1e-12);
    end
    sol=struct('U',U,'P',P,'Shed',S,'Flow',c.H*(c.C*P-D));
end
r.AuditSeconds=toc(audit);r.TotalDispatchSeconds=toc(wall);
end

function r=empty_record()
r=struct('Mode',"fixed_native_engineering",'Status',"NOT_SOLVED",'MIPStartProvided',false, ...
    'HasIncumbent',false,'Objective',NaN,'EnergyCost',NaN,'SwitchCost',NaN, ...
    'ShedPenalty',NaN,'SolverObjective',NaN,'ObjectiveConsistencyError',NaN, ...
    'ObjectiveBound',NaN,'SolverReportedMIPGap',NaN,'ActualRelativeGap',NaN, ...
    'BuildSeconds',0,'SolveSeconds',0,'SolverSeconds',NaN,'AuditSeconds',0, ...
    'TotalDispatchSeconds',0,'StrictFeasible',false,'ModelFeasible',false);
end

function r=attach(r,a)
fields=fieldnames(a);for k=1:numel(fields),r.(fields{k})=a.(fields{k});end
end
