function [beta,violation,phi] = v3_cut_state(cuts,selected)
beta=zeros(1,numel(cuts));violation=beta;
for r=1:numel(cuts)
    cut=cuts{r};beta(r)=cut.Constant+sum(cut.Costs(selected));
    violation(r)=max(0,(beta(r)-cut.Tolerance)/cut.Scale);
end
phi=sum(violation.^2);
end
