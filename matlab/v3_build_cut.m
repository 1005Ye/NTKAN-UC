function cut = v3_build_cut(c,D,U,model,lambda,solverproof,lib,feastol)
% Farkas proof from ORIGINAL rows/bounds. Solver scalar is diagnostic only.
lambda=double(lambda(:));assert(numel(lambda)==size(model.A,1));
assert(all(isfinite(lambda)) && all(lambda(c.T+1:end)>=0),'Invalid inequality multiplier sign');
a=model.A'*lambda;bound=double(a>=0).*model.lb+double(a<0).*model.ub;
minimum=a'*bound;weighted_rhs=lambda'*model.rhs;beta=minimum-weighted_rhs;
scale=max(sum(abs(lambda)),sum(abs(a)));assert(isfinite(scale) && scale>0);
roundoff=64*eps*max(1,sum(abs(a.*bound))+sum(abs(lambda.*model.rhs)));
tau=feastol*(sum(abs(lambda))+sum(abs(a)));
assert(isfinite(beta) && beta>max(tau,roundoff),'Original-model certificate lacks a resolvable positive margin');
n=c.G*c.T;balance=lambda(1:c.T);
rup=reshape(lambda(c.T+(1:n)),c.G,c.T);
rdown=reshape(lambda(c.T+n+(1:n)),c.G,c.T);
lineup=reshape(lambda(c.T+2*n+(1:c.L*c.T)),c.L,c.T);
linedown=reshape(lambda(c.T+2*n+c.L*c.T+(1:c.L*c.T)),c.L,c.T);
coefficient=reshape(a,c.G,c.T);
k=max(coefficient,0).*c.pmin+min(coefficient,0).*c.pmax;
offset=c.H*D;
constant=-balance'*sum(D,1)'-sum(lineup.*(c.limit+offset)+linedown.*(c.limit-offset),'all');
costs=zeros(size(lib.U,1),1);
for g=1:c.G
    rows=lib.Rows{g};costs(rows)=lib.U(rows,:)*k(g,:)'-lib.UpRHS(rows,:)*rup(g,:)'-lib.DownRHS(rows,:)*rdown(g,:)';
end
selected=v3_select_current(lib,U);cached=constant+sum(costs(selected));
assert(abs(cached-beta)<=max(roundoff,64*eps*max(1,abs(beta))),'Cut trajectory expansion differs from original model');
cut=struct('Lambda',lambda,'Coefficient',a,'WeightedRHS',weighted_rhs, ...
    'BetaAtCreation',beta,'SolverFarkasProof',solverproof,'OriginalMatrixCertificateValid',true, ...
    'SolverProofMatchesOriginal',isfinite(solverproof) && abs(beta-solverproof)<=max(1e-5,1e-7*abs(beta)), ...
    'MinimumInequalityMultiplier',min(lambda(c.T+1:end)),'Scale',scale,'Tolerance',tau, ...
    'RoundoffBound',roundoff,'Constant',constant,'Costs',costs,'CandidateAtCreation',U, ...
    'OriginalRHS',model.rhs,'OriginalLowerBound',model.lb,'OriginalUpperBound',model.ub);
end
