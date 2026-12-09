function [best,detail] = v3_best_move(c,load,lib,selected,cuts,o)
% Score all cheap cut deltas, then check the most promising exact trajectories.
[beta,~,phi]=v3_cut_state(cuts,selected);N=size(lib.U,1);nextbeta=zeros(N,numel(cuts));
for r=1:numel(cuts)
    cut=cuts{r};nextbeta(:,r)=beta(r)+cut.Costs-cut.Costs(selected(lib.Generator));
end
scales=cellfun(@(x)x.Scale,cuts);tolerances=cellfun(@(x)x.Tolerance,cuts);
nextphi=sum(max(0,(nextbeta-tolerances)./scales).^2,2);
current_nll=sum(lib.NLL(selected));current_changes=sum(lib.ChangedBits(selected));
nll=current_nll+lib.NLL-lib.NLL(selected(lib.Generator));
changes=current_changes+lib.ChangedBits-lib.ChangedBits(selected(lib.Generator));
% ULP-based progress criterion, homogeneous with the merit's actual magnitude.
progress=32*eps(max(phi,realmin));eligible=find(nextphi<phi-progress);
eligible=setdiff(eligible,selected,'stable');
[~,order]=sortrows([nextphi(eligible),nll(eligible),changes(eligible),lib.Generator(eligible),lib.SwitchHour(eligible)]);
eligible=eligible(order);U=lib.U(selected,:);
capacity=c.pmax'*U;minimum=c.pmin'*U;
lo=sum(lib.Lower(selected,:),1);hi=sum(lib.Upper(selected,:),1);
best=0;checked=0;
for row=eligible'
    g=lib.Generator(row);old=selected(g);delta=lib.U(row,:)-lib.U(old,:);checked=checked+1;
    if any(o.reserve_margin*load-(capacity+c.pmax(g)*delta)>1e-6),continue;end
    if any(minimum+c.pmin(g)*delta-load>1e-6),continue;end
    if any(load-(hi-lib.Upper(old,:)+lib.Upper(row,:))>1e-6),continue;end
    if any(lo-lib.Lower(old,:)+lib.Lower(row,:)-load>1e-6),continue;end
    best=row;break;
end
detail=struct('PhiBefore',phi,'BetaBefore',beta,'StrictDecreaseThreshold',progress, ...
    'ScoredCandidates',N,'ImprovingCandidates',numel(eligible),'NecessaryCheckedCandidates',checked);
if best>0
    changed=selected;changed(lib.Generator(best))=best;
    [b,v,p]=v3_cut_state(cuts,changed);
    assert(p<phi-progress,'Recomputed all-cut score does not decrease');
    detail.PhiAfter=p;detail.BetaAfter=b;detail.ViolationAfter=v;
    detail.NetworkNLLAfter=nll(best);detail.ChangedBitsAfter=changes(best);
end
end
