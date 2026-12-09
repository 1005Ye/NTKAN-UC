function c = uc_case_for_day(c,day,initial)
% Select the observed boundary for this day, shared by all benchmark modes.
if nargin<3
    if ~isfield(c,'initial_by_day') || isempty(c.initial_by_day), return; end
    initial=c.initial_by_day;
end
rows=initial(initial.Day==day,:);
assert(height(rows)==c.G,'Missing initial conditions for day %d',day);
rows=sortrows(rows,'Generator');
assert(isequal(rows.Generator,(1:c.G)'), ...
    'Duplicate or missing generator at initial day %d',day);
c.u0=rows.initial_status; c.p0=rows.initial_power;
c.duration0=c.u0.*rows.initial_up_time+(1-c.u0).*rows.initial_down_time;
% Avoid 0*Inf if legacy initial histories use infinite elapsed time.
c.duration0(c.u0==1)=rows.initial_up_time(c.u0==1);
c.duration0(c.u0==0)=rows.initial_down_time(c.u0==0);
assert(all(c.p0>=c.pmin.*c.u0-1e-4 & c.p0<=c.pmax.*c.u0+1e-4), ...
    'Initial power outside commitment bounds on day %d',day);
assert(all(c.u0(c.pmax<=0)==0),'Unavailable generator initially online');
end
