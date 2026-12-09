function initial = read_initial_conditions(path,G)
% Read either G static rows or keyed Day/Generator rows; always sort by key.
initial=readtable(path,'VariableNamingRule','preserve');
fields={'initial_status','initial_power','initial_up_time','initial_down_time'};
assert(all(ismember(fields,initial.Properties.VariableNames)), ...
    'Initial conditions must contain status, power and elapsed up/down times');
has_day=ismember('Day',initial.Properties.VariableNames);
has_generator=ismember('Generator',initial.Properties.VariableNames);
if has_day
    assert(has_generator,'Daily initial conditions require Generator keys');
else
    assert(height(initial)==G,'Static initial conditions require G rows');
    initial.Day=ones(G,1);
    if ~has_generator, initial.Generator=(1:G)'; end
end
initial=initial(:,[{'Day','Generator'},fields]);
assert(all(isfinite(initial.Day) & initial.Day>=1 & initial.Day==round(initial.Day)), ...
    'Initial Day keys must be positive integers');
assert(all(isfinite(initial.Generator) & initial.Generator>=1 & ...
    initial.Generator<=G & initial.Generator==round(initial.Generator)), ...
    'Initial Generator keys must be integers in 1:G');
initial=sortrows(initial,{'Day','Generator'});
for day=unique(initial.Day)'
    rows=initial.Day==day;
    assert(isequal(initial.Generator(rows),(1:G)'), ...
        'Initial day %d has missing/duplicate generator rows',day);
end
assert(all(ismember(initial.initial_status,[0,1])) && ...
    all(isfinite(initial.initial_power) & initial.initial_power>=0), ...
    'Initial states must be binary and powers finite/nonnegative');
for name={'initial_up_time','initial_down_time'}
    value=initial.(name{1});
    assert(all(value>=0 & (isinf(value) | value==round(value))), ...
        'Initial durations must be nonnegative integer hours or Inf');
end
end
