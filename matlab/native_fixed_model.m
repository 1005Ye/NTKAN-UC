function [model,meta] = native_fixed_model(c,D,U)
% Engineering-only fixed-U QP. Gurobi MATLAB objective is x'*Q*x+obj'*x+objcon.
% x=P(:): generator varies fastest, then hour. Only the last case is cached.
persistent cache
assert(isequal(size(U),[c.G,c.T]) && all(ismember(U(:),[0,1])));
assert(isequal(size(D),[c.B,c.T]) && all(isfinite(D(:))));
key=struct('G',c.G,'T',c.T,'L',c.L,'H',c.H,'C',c.C,'a',c.a,'b',c.b);
hit=~isempty(cache) && isequal(cache.key,key);
if ~hit
    G=c.G; T=c.T; n=G*T;
    history=sparse(2:T,1:T-1,ones(T-1,1),T,T);
    E=kron(speye(T)-history,speye(G));
    balance=kron(speye(T),sparse(ones(1,G)));
    lines=kron(speye(T),sparse(c.H*c.C));
    A=[balance;E;-E;lines;-lines];
    cache=struct('key',key,'A',A,'Q',spdiags(repmat(c.a,T,1),0,n,n), ...
        'obj',full(repmat(c.b,T,1)),'sense',[repmat('=',T,1);repmat('<',2*n+2*c.L*T,1)]);
end
previous=[c.u0,U(:,1:end-1)];V=max(U-previous,0);W=max(previous-U,0);
up=c.ru.*previous+c.su.*V; down=c.rd.*U+c.sd.*W;
up(:,1)=up(:,1)+c.p0;down(:,1)=down(:,1)-c.p0;
line_offset=c.H*D;
line_upper=repmat(c.limit,1,c.T)+line_offset;
line_lower=repmat(c.limit,1,c.T)-line_offset;
lb=c.pmin.*U;ub=c.pmax.*U;
model=struct('A',cache.A,'Q',cache.Q,'obj',cache.obj,'sense',cache.sense, ...
    'rhs',full([sum(D,1)';up(:);down(:);line_upper(:);line_lower(:)]), ...
    'lb',full(lb(:)),'ub',full(ub(:)),'vtype','C','modelsense','min', ...
    'objcon',sum(c.c.*U+c.startup.*V+c.shutdown.*W,'all'));
meta=struct('CacheHit',hit,'Variables',c.G*c.T,'Constraints',size(model.A,1), ...
    'Nonzeros',nnz(model.A),'VariableOrder','P(:), generator-fastest/hour-next', ...
    'QuadraticConvention','x''*Q*x (no one-half)','FixedObjectiveConstant',model.objcon);
end
