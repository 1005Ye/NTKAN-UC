function [c,record] = bootstrap_initial_state(c,o)
% Explicit prior steady operating point, not a relaxation of labelled hour 1.
% Only the first day's known hour-1 load forecast is used to size this point.
c.initial_by_day=table(); c.initial_state_policy='previous_day_terminal';
if ~isempty(o.initial_seed_file)
    seed=read_initial_conditions(o.initial_seed_file,c.G);
    assert(numel(unique(seed.Day))==1,'Initial seed must describe one boundary');
    c=uc_case_for_day(c,seed.Day(1),seed);
    assert(all(isfinite(c.duration0)), ...
        'Rolling initial seed requires finite elapsed hours for its active states');
    record=struct('source','initial_seed_file','path',char(o.initial_seed_file), ...
        'sha256',uc_file_hash(o.initial_seed_file),'successful',true, ...
        'interpretation','User supplied observed pre-horizon state and elapsed hours');
    return;
end
assert(~isempty(c.loads),'Bootstrap requires the first hour load forecast');
seed=c; seed.T=1; seed.u0=zeros(c.G,1); seed.p0=zeros(c.G,1);
seed.duration0=c.mindown; seed.su=c.pmax;
% The auxiliary one-period dispatch selects a steady operating point before
% the horizon. Its transition is bookkeeping, not a physical startup claim.
seed.startup=zeros(c.G,1); seed.shutdown=zeros(c.G,1);
seed_options=o; seed_options.max_switches=Inf; seed_options.allow_load_shedding=false;
[result,solution]=solve_uc_day(seed,c.rate*c.loads(1,1),'cold',[],seed_options);
record=struct('source','network_constrained_steady_seed','successful',result.StrictFeasible, ...
    'known_load_MW',c.loads(1,1),'solver',result, ...
    'interpretation',['Auxiliary one-hour pre-horizon steady operating point; ', ...
    'startup transition unmodelled only in this seed selection; normal labels retain original SU/SD and hour-1 ramps']);
if ~result.StrictFeasible, return; end
c.u0=round(solution.U(:,end));
c.p0=min(max(solution.P(:,end),c.pmin.*c.u0),c.pmax.*c.u0);
c.duration0=c.u0.*c.minup+(1-c.u0).*c.mindown;
record.elapsed_assumption='Seed units have already fulfilled minimum up/down durations';
end
