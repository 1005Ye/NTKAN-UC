function [r,sol] = solve_uc_day(c,D,mode,candidate,o)
% One formulation for cold UC, warm-start UC and fixed-state ED.
% Export explicitly to the Gurobi MATLAB API so partial MIP starts, status,
% bound and actual incumbent gap are available without wrapper assumptions.
o=uc_options(o); wall=tic; build=tic;
assert(isequal(size(D),[c.B,c.T]) && all(isfinite(D(:))) && all(sum(D,1)>=0));
fixed=startsWith(string(mode),"fixed"); warm=string(mode)=="warm";
project=string(mode)=="hard_project";
r=empty_record(mode); sol=struct('U',[],'P',[],'Shed',[],'Flow',[]);
if project
    assert(~o.allow_load_shedding,'Hard projection does not allow load shedding');
    assert(isequal(size(candidate),[c.G,c.T]) && all(ismember(candidate(:),[0,1])), ...
        'Projection reference must be a binary network schedule');
    r.ProjectionDistance=NaN; r.ProjectionBound=NaN;
    r.ProjectionSolverObjective=NaN; r.ProjectionObjectiveConsistencyError=NaN;
    r.ProjectionSolverReportedMIPGap=NaN; r.ProjectionMinimumEditsProven=false;
end
if fixed
    assert(isequal(size(candidate),[c.G,c.T]),'Fixed state shape mismatch');
    a=audit_uc_solution(c,D,candidate,[],[],o);
    if ~a.CommitmentValid
        r.Status="FIXED_COMMITMENT_INFEASIBLE"; r=attach_audit(r,a);
        r.BuildSeconds=toc(build); r.TotalDispatchSeconds=toc(wall); return;
    end
end
yalmip('clear');
G=c.G; T=c.T;
if fixed
    U=double(candidate); previous=[c.u0,U(:,1:end-1)];
    V=max(U-previous,0); W=max(previous-U,0);
else
    U=binvar(G,T,'full'); V=binvar(G,T,'full'); W=binvar(G,T,'full');
    previous=[c.u0,U(:,1:end-1)];
end
P=sdpvar(G,T,'full');
F=[P>=repmat(c.pmin,1,T).*U, P<=repmat(c.pmax,1,T).*U];
if ~fixed
    F=[F,U-previous==V-W,V+W<=1,sum(V+W,2)<=o.max_switches];
    zero=c.pmax<=0;
    if any(zero), F=[F,U(zero,:)==0]; end
    for i=1:G
        required=c.u0(i)*c.minup(i)+(1-c.u0(i))*c.mindown(i);
        remaining=min(T,max(0,required-c.duration0(i)));
        if remaining>0, F=[F,U(i,1:remaining)==c.u0(i)]; end
        for t=1:T
            last=min(T,t+c.minup(i)-1);
            F=[F,sum(U(i,t:last))>=(last-t+1)*V(i,t)];
            last=min(T,t+c.mindown(i)-1);
            F=[F,sum(1-U(i,t:last))>=(last-t+1)*W(i,t)];
        end
    end
    F=[F,c.pmax'*U>=o.reserve_margin*sum(D,1)];
end
priorP=[c.p0,P(:,1:end-1)];
F=[F,P-priorP<=repmat(c.ru,1,T).*previous+repmat(c.su,1,T).*V, ...
    priorP-P<=repmat(c.rd,1,T).*U+repmat(c.sd,1,T).*W];
if o.allow_load_shedding
    S=sdpvar(c.B,T,'full');
    F=[F,S>=0,S<=o.max_shed_fraction*max(D,0)];
else
    S=zeros(c.B,T);
end
effective=D-S;
F=[F,sum(P,1)==sum(effective,1)];
flow=c.H*(c.C*P-effective);
F=[F,flow<=repmat(c.limit,1,T),flow>=-repmat(c.limit,1,T)];
energy=sum(sum(repmat(c.a,1,T).*P.^2+repmat(c.b,1,T).*P+repmat(c.c,1,T).*U));
switching=sum(sum(repmat(c.startup,1,T).*V+repmat(c.shutdown,1,T).*W));
objective=energy+switching+o.value_of_lost_load*sum(S(:));
if project
    % Binary Hamming distance is linear. P remains jointly constrained by the
    % identical UC feasible set; economic costs are not this stage's objective.
    objective=sum(candidate+(1-2*candidate).*U,'all');
end
ops=sdpsettings('solver','gurobi','verbose',o.verbose,'removeequalities',0);
[model,recovery,diagnostic]=uc_export_model(F,objective,ops);
if ~isempty(diagnostic) && diagnostic.problem~=0
    error('YALMIP export failed: %s',diagnostic.info);
end
if isfield(model,'params'), model=rmfield(model,'params'); end
% An explicit MIP start is a suggestion; U/V/W remain decision variables.
if warm || project
    assert(isequal(size(candidate),[G,T]),'MIP-start shape mismatch');
    assert(all(ismember(candidate(:),[0,1])),'MIP start must be binary');
    model.start=nan(numel(model.obj),1);
    pp=[c.u0,candidate(:,1:end-1)];
    vars={U,V,W}; starts={candidate,max(candidate-pp,0),max(pp-candidate,0)};
    if project, vars={U}; starts={candidate}; end % Network U only; never label P/U.
    for k=1:numel(vars)
        % A plain full matrix has one unit coefficient per element. Use its
        % explicit basis mapping instead of assuming sorted variable IDs
        % coincide with candidate(:) order.
        ids=getvariables(vars{k}); basis_start=getbase(vars{k});
        [rr,cc,vv]=find(basis_start(:,2:end));
        assert(numel(rr)==G*T && all(vv==1) && numel(unique(rr))==G*T, ...
            'MIP start mapping requires independent full matrix variables');
        [ok,ix]=ismember(ids(cc),recovery.used_variables);
        assert(all(ok),'Unexpected YALMIP variable recovery map for MIP start');
        values=starts{k}(:); model.start(ix)=values(rr);
    end
    r.MIPStartProvided=true;
end
params=struct('OutputFlag',o.verbose,'TimeLimit',o.time_limit, ...
    'MIPGap',o.mip_gap,'Threads',o.threads,'Seed',o.seed, ...
    'FeasibilityTol',1e-6,'IntFeasTol',1e-6);
if project, params.MIPGap=0; end
r.BuildSeconds=toc(build);
clock=tic; result=gurobi(model,params); r.SolveSeconds=toc(clock);
r.Status=string(result.status);
if isfield(result,'runtime'), r.SolverSeconds=result.runtime; end
if isfield(result,'mipgap')
    if project, r.ProjectionSolverReportedMIPGap=result.mipgap;
    else, r.SolverReportedMIPGap=result.mipgap; end
end
% Exporters may omit a constant. The projection constant belongs to Hamming,
% not to an economic lower bound.
basis=getbase(objective); offset=full(basis(1));
if isfield(model,'objcon'), offset=offset-model.objcon; end
if isfield(result,'objbound')
    if project, r.ProjectionBound=result.objbound+offset;
    else, r.ObjectiveBound=result.objbound+offset; end
end
audit=tic;
r.HasIncumbent=isfield(result,'x') && all(isfinite(result.x));
if r.HasIncumbent
    assert(numel(result.x)>=numel(recovery.used_variables));
    % YALMIP's documented recovery mapping (removeequalities=0 above).
    recovered=result.x;
    if isfield(recovery,'H') && ~isempty(recovery.H)
        recovered=recovery.x_equ+recovery.H*result.x;
    end
    assert(numel(recovered)==numel(recovery.used_variables), ...
        'Unexpected exported-model recovery dimension');
    assign(recover(recovery.used_variables),recovered);
    if fixed, uv=U; else, uv=value(U); end
    pv=value(P);
    if o.allow_load_shedding, sv=value(S); else, sv=S; end
    a=audit_uc_solution(c,D,uv,pv,sv,o); r=attach_audit(r,a);
    vp=max(uv-[c.u0,uv(:,1:end-1)],0);
    wp=max([c.u0,uv(:,1:end-1)]-uv,0);
    r.EnergyCost=sum(c.a.*pv.^2+c.b.*pv+c.c.*uv,'all');
    r.SwitchCost=sum(c.startup.*vp+c.shutdown.*wp,'all');
    r.ShedPenalty=o.value_of_lost_load*sum(sv,'all');
    r.Objective=r.EnergyCost+r.SwitchCost+r.ShedPenalty;
    if project
        r.ProjectionDistance=sum(abs(uv-candidate),'all');
        r.ProjectionSolverObjective=result.objval+offset;
        r.ProjectionObjectiveConsistencyError=abs(r.ProjectionDistance-r.ProjectionSolverObjective);
        r.ProjectionMinimumEditsProven=a.StrictFeasible && isfinite(r.ProjectionBound) && ...
            ceil(r.ProjectionBound-o.logic_tolerance)>=round(r.ProjectionDistance) && ...
            r.ProjectionBound<=r.ProjectionDistance+o.logic_tolerance;
    else
        r.SolverObjective=result.objval+offset;
        r.ObjectiveConsistencyError=abs(r.Objective-r.SolverObjective);
        if isfinite(r.ObjectiveBound)
            r.ActualRelativeGap=abs(r.Objective-r.ObjectiveBound)/max(abs(r.Objective),1e-12);
        end
    end
    sol.U=uv; sol.P=pv; sol.Shed=sv; sol.Flow=c.H*(c.C*pv-D+sv);
end
r.AuditSeconds=toc(audit); r.TotalDispatchSeconds=toc(wall);
end

function r=empty_record(mode)
r=struct('Mode',string(mode),'Status',"NOT_SOLVED",'MIPStartProvided',false, ...
    'HasIncumbent',false,'Objective',NaN,'EnergyCost',NaN,'SwitchCost',NaN, ...
    'ShedPenalty',NaN,'SolverObjective',NaN,'ObjectiveConsistencyError',NaN, ...
    'ObjectiveBound',NaN,'SolverReportedMIPGap',NaN,'ActualRelativeGap',NaN, ...
    'BuildSeconds',0,'SolveSeconds',0,'SolverSeconds',NaN,'AuditSeconds',0, ...
    'TotalDispatchSeconds',0);
a=struct('IntegralityResidual',NaN,'StatusBoundsViolation',NaN, ...
    'ZeroCapacityViolation',NaN,'SwitchViolation',NaN,'MinUpViolation',NaN, ...
    'MinDownViolation',NaN,'InitialDurationViolation',NaN, ...
    'ReserveViolationMW',NaN,'CommitmentValid',false,'BalanceResidualMW',NaN, ...
    'OutputViolationMW',NaN,'RampViolationMW',NaN,'LineViolationMW',NaN, ...
    'ShedBoundsViolationMW',NaN,'LoadShedMWh',NaN,'MaxLineUtilization',NaN, ...
    'ModelFeasible',false,'StrictFeasible',false);
r=attach_audit(r,a);
end

function r=attach_audit(r,a)
f=fieldnames(a); for k=1:numel(f), r.(f{k})=a.(f{k}); end
end

function [model,recovery,diagnostic] = uc_export_model(F,objective,options)
% Local to this file: no dependency on detecting a newly added UNC file.
% MATLAB's live-script export has the same name as YALMIP's model exporter.
yalmip_folder=fileparts(which('yalmip'));
export_file=fullfile(yalmip_folder,'export.m');
assert(~isempty(yalmip_folder) && isfile(export_file), ...
    'Cannot locate export.m beside the active YALMIP yalmip.m');
previous_path=path;
restore_path=onCleanup(@()path(previous_path)); %#ok<NASGU>
addpath(yalmip_folder,'-begin');
exporter=str2func('export');
resolved=functions(exporter);
assert(strcmpi(resolved.file,export_file), ...
    'Expected YALMIP export at %s, but MATLAB resolved %s',export_file,resolved.file);
[model,recovery,diagnostic]=exporter(F,objective,options);
end
