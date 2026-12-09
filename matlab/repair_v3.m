function out = repair_v3(c,D,U,q,raw,o,limits)
% Bounded, solver-guided single-unit trajectory search; no free binary model.
assert(limits.maxLP==20 && limits.maxMoves==200 && o.max_switches==1);
assert(~o.allow_load_shedding && o.mw_tolerance==1e-4 && o.logic_tolerance==1e-5);
load=sum(D,1);lib=v3_trajectory_library(c,q,raw);selected=v3_select_current(lib,U);
assert(all(o.reserve_margin*load-c.pmax'*U<=1e-6) && all(c.pmin'*U-load<=1e-6));
assert(all(load-sum(lib.Upper(selected,:),1)<=1e-6) && all(sum(lib.Lower(selected,:),1)-load<=1e-6));
initial=U;cuts={};moves={};lp_log={};reason='LP_budget_exhausted';success=false;
final_r=struct();final_sol=struct('U',[],'P',[],'Shed',[],'Flow',[]);final_meta=struct();
lp_witness=struct('U',[],'P',[],'Shed',[],'Flow',[]);
params=struct('OutputFlag',o.verbose,'TimeLimit',o.time_limit,'Threads',o.threads, ...
    'Seed',o.seed,'FeasibilityTol',1e-6,'IntFeasTol',1e-6,'InfUnbdInfo',1,'DualReductions',0);
for call=1:limits.maxLP
    [model,meta]=native_fixed_model(c,D,U);model.obj=zeros(c.G*c.T,1);model.Q=sparse(c.G*c.T,c.G*c.T);model.objcon=0;
    result=gurobi(model,params);
    record=struct('Call',call,'Candidate',U,'Status',char(result.status),'Result',result,'Params',params,'ModelMeta',meta);
    if isfield(result,'x') && all(isfinite(result.x))
        P=reshape(result.x,c.G,c.T);S=zeros(c.B,c.T);audit=audit_uc_solution(c,D,U,P,S,o);record.Audit=audit;
        lp_log{end+1}=record;
        if ~audit.StrictFeasible,reason='LP_witness_failed_full_audit';break;end
        lp_witness=struct('U',U,'P',P,'Shed',S,'Flow',c.H*(c.C*P-D));
        [final_r,final_sol,final_meta]=solve_fixed_native(c,D,U,o);
        success=final_r.HasIncumbent && final_r.StrictFeasible;
        if success,reason='fixed_U_economic_dispatch_audited';else,reason='economic_dispatch_failed';end
        break;
    end
    if ~strcmp(result.status,'INFEASIBLE') || ~isfield(result,'farkasdual')
        lp_log{end+1}=record;reason='LP_no_feasible_witness_or_valid_certificate';break;
    end
    proof=NaN;if isfield(result,'farkasproof'),proof=result.farkasproof;end
    try
        cut=v3_build_cut(c,D,U,model,result.farkasdual,proof,lib,params.FeasibilityTol);
    catch error
        record.CertificateError=error.message;lp_log{end+1}=record;reason='certificate_rejected';break;
    end
    cuts{end+1}=cut;record.CutIndex=numel(cuts);lp_log{end+1}=record;
    if call==limits.maxLP,reason='LP_budget_exhausted';break;end
    while true
        [~,violation,~]=v3_cut_state(cuts,selected);if ~any(violation>0),break;end
        if numel(moves)>=limits.maxMoves,reason='move_budget_exhausted';break;end
        [row,detail]=v3_best_move(c,load,lib,selected,cuts,o);
        if row==0,reason='local_stall';break;end
        g=lib.Generator(row);old=selected(g);selected(g)=row;U(g,:)=lib.U(row,:);
        detail.Move=numel(moves)+1;detail.AfterLP=call;detail.Generator=g;
        detail.SwitchHour=lib.SwitchHour(row);detail.Before=lib.U(old,:);detail.After=U(g,:);
        detail.LibraryRowBefore=old;detail.LibraryRowAfter=row;moves{end+1}=detail;
    end
    if strcmp(reason,'local_stall') || strcmp(reason,'move_budget_exhausted'),break;end
end
out=struct('Success',success,'Reason',reason,'InitialCandidate',initial,'Candidate',U, ...
    'FinalRecord',final_r,'FinalSolution',final_sol,'FinalMeta',final_meta,'LPWitness',lp_witness, ...
    'LPLog',{lp_log},'Cuts',{cuts},'Moves',{moves},'LPCalls',numel(lp_log),'MoveCount',numel(moves), ...
    'Limits',limits,'NoFullUCFallback',true,'NoRelaxedOutputAccepted',true);
end
