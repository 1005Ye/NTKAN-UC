function c = load_uc_case(system,data_dir,o)
% Load named columns, never infer MinTU/MinTD from ambiguous column order.
o = uc_options(o);
case_dir = o.case_dir;
if isempty(case_dir)
    case_dir=data_dir;
    label_meta=fullfile(data_dir,'label_config.json');
    if ~isfile(fullfile(case_dir,'bus.csv')) && isfile(label_meta)
        meta=jsondecode(fileread(label_meta)); case_dir=meta.source_case_dir;
    end
end
g=readtable(fullfile(data_dir,'gen.csv'),'VariableNamingRule','preserve');
p=readtable(fullfile(data_dir,'price.csv'),'VariableNamingRule','preserve');
b=readtable(fullfile(case_dir,'bus.csv'),'VariableNamingRule','preserve');
l=readtable(fullfile(case_dir,'branch.csv'),'VariableNamingRule','preserve');
if string(system)=="118"
    c.pmin=g.MinProd; c.pmax=g.MaxProd; c.ru=g.RampUp;
    if ismember('RampDw',g.Properties.VariableNames), c.rd=g.RampDw;
    else, c.rd=g.RampDown; end
    c.minup=g.MinTU; c.mindown=g.MinTD; c.bus_ids=b.BusNo;
    c.genbus=g.bus; limits=l.Pmax;
elseif string(system)=="2383"
    c.pmin=g.pmin; c.pmax=g.pmax; c.ru=g.rup; c.rd=g.rdown;
    c.minup=g.tgon; c.mindown=g.tgoff; c.bus_ids=b.bus_i;
    c.genbus=g.bus; limits=l.limit;
else
    error('system must be 118 or 2383');
end
c.G=height(g); c.B=height(b); c.T=24;
c.minup=max(1,round(c.minup)); c.mindown=max(1,round(c.mindown));
c.su=max(c.pmin,c.ru); c.sd=max(c.pmin,c.rd);
if ismember('StartRamp',g.Properties.VariableNames), c.su=g.StartRamp;
elseif ismember('StartUpRamp',g.Properties.VariableNames), c.su=g.StartUpRamp; end
if ismember('ShutRamp',g.Properties.VariableNames), c.sd=g.ShutRamp;
elseif ismember('ShutDownRamp',g.Properties.VariableNames), c.sd=g.ShutDownRamp; end
c.a=p.a; c.b=p.b; c.c=p.c;
[c.startup,c.startup_source]=switch_cost(p,o.startup_cost,c.G, ...
    {'SUcost','StartUpCost','startup_cost'},'startup_cost');
[c.shutdown,c.shutdown_source]=switch_cost(p,o.shutdown_cost,c.G, ...
    {'SDcost','ShutDownCost','shutdown_cost'},'shutdown_cost');
% Newly generated labels record the exact cost vectors used. Reuse them
% unless the caller deliberately supplies a different experimental option.
label_meta=fullfile(data_dir,'label_config.json');
if isfile(label_meta)
    meta=jsondecode(fileread(label_meta));
    if isempty(o.startup_cost) && isfield(meta,'effective_startup_cost')
        c.startup=expand(meta.effective_startup_cost,c.G);
        c.startup_source='label_config.json:effective_startup_cost';
    end
    if isempty(o.shutdown_cost) && isfield(meta,'effective_shutdown_cost')
        c.shutdown=expand(meta.effective_shutdown_cost,c.G);
        c.shutdown_source='label_config.json:effective_shutdown_cost';
    end
    assert(all(isfinite([c.startup;c.shutdown]) & [c.startup;c.shutdown]>=0));
end
initial_status=zeros(c.G,1); initial_power=zeros(c.G,1);
elapsed_up=c.minup; elapsed_down=c.mindown;
if isfile(fullfile(data_dir,'initial_conditions.csv'))
    init=read_initial_conditions(fullfile(data_dir,'initial_conditions.csv'),c.G);
    assert(numel(unique(init.Day))==1,'Static initial_conditions.csv requires one boundary');
    initial_status=init.initial_status; initial_power=init.initial_power;
    elapsed_up=init.initial_up_time; elapsed_down=init.initial_down_time;
end
if isempty(o.initial_status), c.u0=initial_status;
else, c.u0=expand(o.initial_status,c.G); end
if isempty(o.initial_power), c.p0=initial_power;
else, c.p0=expand(o.initial_power,c.G); end
if isempty(o.initial_duration)
    c.duration0=elapsed_down; c.duration0(c.u0==1)=elapsed_up(c.u0==1);
else, c.duration0=expand(o.initial_duration,c.G); end
c.initial_state_policy=char(o.initial_state_policy); c.initial_by_day=table();
daily_initial=fullfile(data_dir,'initial_conditions_by_day.csv');
if isfile(daily_initial)
    assert(isempty(o.initial_status) && isempty(o.initial_power) && isempty(o.initial_duration), ...
        'Static initial options cannot override a daily-boundary dataset');
    c.initial_by_day=read_initial_conditions(daily_initial,c.G);
    c=uc_case_for_day(c,min(c.initial_by_day.Day));
    c.initial_state_policy='daily_observed_v1';
    c.initial_conditions_sha256=uc_file_hash(daily_initial);
end
assert(all(c.pmax>=c.pmin & c.pmin>=0) && all(c.a>=0));
assert(all(c.ru>=0 & c.rd>=0 & c.su>=0 & c.sd>=0));
assert(all(ismember(c.u0,[0,1])) && all(c.duration0>=0));
assert(all(isinf(c.duration0) | c.duration0==round(c.duration0)), ...
    'Initial durations must be integer hours or Inf');
assert(all(c.p0>=c.pmin.*c.u0 & c.p0<=c.pmax.*c.u0));
[ok,row]=ismember(c.genbus,c.bus_ids); assert(all(ok),'Unknown generator bus');
c.C=sparse(row,(1:c.G)',ones(c.G,1),c.B,c.G);
active=true(height(l),1);
if ismember('status',l.Properties.VariableNames), active=l.status~=0; end
c.line_ids=find(active); c.limit=double(limits(active));
assert(all(isfinite(c.limit) & c.limit>0),'Active line limits must be positive');
H=readmatrix(fullfile(case_dir,'ptdf.csv'));
assert(isequal(size(H),[height(l),c.B]),'PTDF shape differs from network');
c.H=H(active,:); c.L=sum(active);
base_pd=double(b.Pd);
assert(all(isfinite(base_pd)) && sum(base_pd)>0,'Invalid net bus-load distribution');
% Preserve negative Pd (fixed net injection) in the supplied Polish case.
% This is the same signed distribution used by the original label generator.
c.rate=base_pd/sum(base_pd);
c.system=string(system); c.data_dir=char(data_dir); c.case_dir=char(case_dir);
c.load_file=o.load_file;
if isempty(c.load_file)
    candidates={'total_load_24.csv','new_busloads.csv'};
    for k=1:numel(candidates)
        f=fullfile(data_dir,candidates{k});
        if isfile(f), c.load_file=f; break; end
    end
end
c.loads=[];
if ~isempty(c.load_file)
    c.loads=readmatrix(c.load_file);
    assert(size(c.loads,1)==24 && all(isfinite(c.loads(:))), ...
        'load_file must be 24 by days, with no identifier column');
end
end

function [values,source]=switch_cost(price,option,n,aliases,option_name)
% A named monetary startup/shutdown cost is not a fuel price or tie-break.
if ~isempty(option)
    values=expand(option,n); source=['options.',option_name];
else
    hit=find(ismember(aliases,price.Properties.VariableNames),1);
    if isempty(hit)
        values=zeros(n,1); source='missing_named_cost_column_zero';
    else
        name=aliases{hit}; values=double(price.(name)(:)); source=['price.csv:',name];
    end
end
assert(numel(values)==n && all(isfinite(values) & values>=0), ...
    'Startup/shutdown cost must be a nonnegative scalar or one value per generator');
end

function x=expand(x,n,default)
if nargin<3, default=0; end
if isempty(x), x=default; end
if isscalar(x), x=repmat(double(x),n,1); else, x=double(x(:)); end
assert(numel(x)==n,'Initial-state/cost vector length mismatch');
end
