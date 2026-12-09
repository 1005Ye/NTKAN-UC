function lib = v3_trajectory_library(c,q,raw)
% At most25 legal trajectories per unit; known daily boundary is immutable.
assert(isequal(size(q),[c.G,c.T]) && all(isfinite(q(:))) && all(q(:)>=0 & q(:)<=1));
assert(isequal(size(raw),[c.G,c.T]) && all(ismember(raw(:),[0,1])));
lib=struct('U',zeros(0,c.T),'Lower',zeros(0,c.T),'Upper',zeros(0,c.T), ...
    'UpRHS',zeros(0,c.T),'DownRHS',zeros(0,c.T),'Generator',zeros(0,1), ...
    'SwitchHour',zeros(0,1),'NLL',zeros(0,1),'ChangedBits',zeros(0,1));
lib.Rows=cell(c.G,1);p=min(max(q,1e-12),1-1e-12);
for g=1:c.G
    required=c.u0(g)*c.minup(g)+(1-c.u0(g))*c.mindown(g);
    remaining=max(0,required-c.duration0(g));
    for hour=[0,(1:c.T)] % zero denotes no change; deterministic order
        if hour>0 && hour<=remaining,continue;end
        u=repmat(c.u0(g),1,c.T);if hour>0,u(hour:end)=1-c.u0(g);end
        if c.pmax(g)<=1e-6 && any(u),continue;end
        previous=[c.u0(g),u(1:end-1)];v=max(u-previous,0);w=max(previous-u,0);
        up=c.ru(g)*previous+c.su(g)*v;down=c.rd(g)*u+c.sd(g)*w;
        lower=c.pmin(g)*u;upper=c.pmax(g)*u;
        for t=1:c.T
            if t==1,pl=c.p0(g);pu=c.p0(g);else,pl=lower(t-1);pu=upper(t-1);end
            lower(t)=max(lower(t),pl-down(t));upper(t)=min(upper(t),pu+up(t));
        end
        for t=c.T-1:-1:1
            lower(t)=max(lower(t),lower(t+1)-up(t+1));
            upper(t)=min(upper(t),upper(t+1)+down(t+1));
        end
        if any(lower-upper>1e-6),continue;end
        up(1)=up(1)+c.p0(g);down(1)=down(1)-c.p0(g);
        row=size(lib.U,1)+1;lib.Rows{g}(end+1)=row;
        lib.U(row,:)=u;lib.Lower(row,:)=lower;lib.Upper(row,:)=upper;
        lib.UpRHS(row,:)=up;lib.DownRHS(row,:)=down;
        lib.Generator(row,1)=g;lib.SwitchHour(row,1)=hour;
        lib.NLL(row,1)=-sum(u.*log(p(g,:))+(1-u).*log1p(-p(g,:)));
        lib.ChangedBits(row,1)=sum(u~=raw(g,:));
    end
    assert(~isempty(lib.Rows{g}),'No legal reachable trajectory for generator %d',g);
end
end
