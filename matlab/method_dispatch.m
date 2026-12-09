function [r,sol,v3,p]=method_dispatch(c,D,pred,o)
p=struct('V3Seconds',0,'EDWallSeconds',0,'BuildSeconds',0,'SolveSeconds',0,'AuditSeconds',0,'OtherSeconds',0,'V3Called',false);
v3=struct();sol=struct('U',[],'P',[],'Shed',[],'Flow',[]);
r=struct('Mode','fixed_repaired','Status','V2_NECESSARY_CHECK_FAILED','Objective',NaN,'StrictFeasible',false);
if ~pred.v2_passed,return;end
t=tic;[r,sol]=solve_uc_day(c,D,'fixed_repaired',double(pred.input_v2),o);elapsed=toc(t);
p=add_dispatch(p,r,elapsed);
if ~r.StrictFeasible
    p.V3Called=true;t=tic;
    v3=repair_v3(c,D,double(pred.input_v2),double(pred.q),double(pred.input_raw),o,struct('maxLP',20,'maxMoves',200));
    elapsed=toc(t);
    if ~isempty(fieldnames(v3.FinalRecord))
        r=v3.FinalRecord;sol=v3.FinalSolution;
        p=add_dispatch(p,r,r.TotalDispatchSeconds);p.V3Seconds=elapsed-r.TotalDispatchSeconds;
    else
        p.V3Seconds=elapsed;
        r=struct('Mode','v3','Status',['V3_',v3.Reason],'Objective',NaN,'StrictFeasible',false);
    end
end
end
function p=add_dispatch(p,r,elapsed)
p.EDWallSeconds=p.EDWallSeconds+elapsed;p.BuildSeconds=p.BuildSeconds+r.BuildSeconds;
p.SolveSeconds=p.SolveSeconds+r.SolveSeconds;p.AuditSeconds=p.AuditSeconds+r.AuditSeconds;
p.OtherSeconds=p.OtherSeconds+elapsed-r.BuildSeconds-r.SolveSeconds-r.AuditSeconds;
end
