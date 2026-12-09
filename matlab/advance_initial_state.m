function next = advance_initial_state(c,U,P)
% Carry the executed terminal state and its true elapsed duration to next day.
assert(isequal(size(U),[c.G,c.T]) && isequal(size(P),size(U)));
assert(all(isfinite([U(:);P(:)])) && all(abs(U(:)-round(U(:)))<=1e-5));
U=round(U); state=c.u0; age=c.duration0;
for t=1:c.T
    changed=U(:,t)~=state;
    age(changed)=1; age(~changed)=age(~changed)+1;
    state=U(:,t);
end
next=c; next.u0=state; next.duration0=age;
% Remove numerical boundary tolerance, not genuine physical violations.
next.p0=min(max(P(:,end),c.pmin.*state),c.pmax.*state);
assert(max(abs(next.p0-P(:,end)))<=1e-4,'Terminal power outside output bounds');
end
