function s = uc_resume_labels(c,o,checkpoint_file)
% Read and validate a label checkpoint without writing files or solving UC.
o=uc_options(o); s=load(checkpoint_file);
required={'state','power','completed','rows','initialization','c','o'};
assert(all(isfield(s,required)), ...
    'Checkpoint has no recoverable initialized case; keep it and use a new output directory');
assert(s.initialization.successful, ...
    'Initialization did not succeed; inspect initialization_record.json before restarting');
previous=uc_options(s.o);
ignored={'resume_labels','verbose','days','case_dir','load_file','timing_file','initial_seed_file'};
for field=setdiff(fieldnames(o),ignored)'
    name=field{1};
    assert(isequaln(o.(name),previous.(name)), ...
        'Resume setting changed: %s. Restore its original value or use a new output directory',name);
end
% Compare effective model inputs, allowing the same files to be relocated.
fields={'system','G','B','T','L','pmin','pmax','ru','rd','su','sd','minup','mindown', ...
    'a','b','c','startup','shutdown','bus_ids','genbus','C','H','line_ids','limit','rate','loads'};
for field=fields
    name=field{1};
    assert(isfield(s.c,name) && isequaln(c.(name),s.c.(name)), ...
        'Resume data changed: %s. Restore the original inputs or use a new output directory',name);
end
if ~isempty(o.initial_seed_file) || ~isempty(previous.initial_seed_file)
    assert(~isempty(o.initial_seed_file) && ~isempty(previous.initial_seed_file) && ...
        isfield(s.initialization,'sha256') && ...
        strcmpi(uc_file_hash(o.initial_seed_file),s.initialization.sha256), ...
        'Initial seed changed since this checkpoint');
end
N=size(c.loads,2); days=1:N;
if ~isempty(o.days), days=o.days(:)'; end
assert(all(days>=1 & days<=N & days==round(days)) && numel(unique(days))==numel(days));
assert(isequal(size(s.state),[c.G*c.T,N]) && isequal(size(s.power),size(s.state)) && ...
    numel(s.completed)==N && all(ismember(s.completed(:),[false,true])), ...
    'Checkpoint dimensions do not match this dataset');
s.completed=logical(s.completed(:)'); done=find(s.completed);
assert(all(ismember(done,days)),'Requested days exclude previously completed label days');
rolling=strcmp(o.initial_state_policy,'previous_day_terminal');
s.reconstructed_initial_rows=~isfield(s,'initial_rows');
observed=table();
if s.reconstructed_initial_rows
    % Old direct MAT writes can leave the numeric checkpoint intact but omit
    % its table. Recover only with an independently exported seed and history.
    assert(rolling,'A missing initial-state table can only be reconstructed for rolling labels');
    folder=fileparts(checkpoint_file);
    seed_file=fullfile(folder,'initial_conditions.csv');
    daily_file=fullfile(folder,'initial_conditions_by_day.csv');
    assert(isfile(seed_file) && isfile(daily_file), ...
        'Checkpoint initial-state table is missing, and seed/history CSVs are unavailable');
    s.seed=read_initial_conditions(seed_file,c.G);
    observed=read_initial_conditions(daily_file,c.G);
    assert(all(s.seed.Day==1) && any(observed.Day==1), ...
        'Missing-table recovery requires the first-day seed in both CSV exports');
    s.initial_rows=s.seed([],:);
end
if rolling
    assert(isequal(days,1:numel(days)) && isequal(done,1:numel(done)), ...
        'Rolling resume requires a continuous successful prefix beginning at day 1');
else
    assert(isequaln(c.initial_by_day,s.c.initial_by_day),'Daily input initial states changed');
end
assert(all(isfinite(s.state(:,done)),'all') && all(ismember(s.state(:,done),[0,1]),'all') && ...
    all(isfinite(s.power(:,done)),'all'),'Completed checkpoint labels contain invalid values');
% The MAT file is authoritative: CSV exports can lag behind its last save.
if ~isempty(done)
    assert(~isempty(s.rows) && all(isfield(s.rows,{'Day','StrictFeasible'})), ...
        'Checkpoint is missing successful-day solver records');
    ordered=zeros(numel(done),1);
    for k=1:numel(done)
        hit=find([s.rows.Day]==done(k));
        assert(numel(hit)==1 && s.rows(hit).StrictFeasible, ...
            'Checkpoint solver record is missing or duplicated for day %d',done(k));
        ordered(k)=hit;
    end
    s.rows=s.rows(ordered);
else
    s.rows=struct([]);
end
if isfield(s,'seed') && ~isempty(s.seed)
    seed=s.seed;
elseif ~isempty(s.initial_rows) && any(s.initial_rows.Day==1)
    seed=s.initial_rows(s.initial_rows.Day==1,:);
elseif isempty(done)
    seed=initial_conditions_table(s.c,1);
else
    assert(~rolling,'Checkpoint is missing the first-day initial state');
    seed=initial_conditions_table(c,1);
end
seed=sortrows(seed,'Generator');
assert(height(seed)==c.G && all(seed.Day==1) && isequal(seed.Generator,(1:c.G)'), ...
    'Checkpoint initial seed is incomplete');
cursor=c;
if rolling
    cursor.initial_by_day=table();
    cursor=uc_case_for_day(cursor,1,seed);
end
for day=done
    if ~rolling, cursor=uc_case_for_day(c,day); end
    expected=initial_conditions_table(cursor,day);
    if s.reconstructed_initial_rows
        s.initial_rows=[s.initial_rows;expected]; %#ok<AGROW>
        if any(observed.Day==day)
            actual=observed(observed.Day==day,:);
            assert(csv_boundary_matches(actual,expected), ...
                'Saved initial-state CSV conflicts with reconstructed day %d',day);
        end
    else
        actual=sortrows(s.initial_rows(s.initial_rows.Day==day,:),'Generator');
        assert(isequaln(actual,expected),'Checkpoint initial-state chain differs at day %d',day);
    end
    if rolling
        cursor=advance_initial_state(cursor,reshape(s.state(:,day),c.G,c.T), ...
            reshape(s.power(:,day),c.G,c.T));
    end
end
if rolling
    assert(isequaln(cursor.u0,s.c.u0) && isequaln(cursor.p0,s.c.p0) && ...
        isequaln(cursor.duration0,s.c.duration0),'Checkpoint next-day boundary is inconsistent');
    if s.reconstructed_initial_rows
        next=numel(done)+1;
        assert(all(ismember(observed.Day,[done,next])), ...
            'Saved initial-state CSV extends beyond this checkpoint');
        if any(observed.Day==next)
            assert(csv_boundary_matches(observed(observed.Day==next,:), ...
                initial_conditions_table(cursor,next)), ...
                'Saved initial-state CSV conflicts with the next-day boundary');
        end
    end
    s.c=cursor;
else
    s.c=c;
end
if isempty(s.initial_rows)
    s.initial_rows=seed([],:);
else
    s.initial_rows=sortrows(s.initial_rows(ismember(s.initial_rows.Day,done),:),{'Day','Generator'});
end
% Failed/unattempted days are retried; do not append a second row for them.
s.state(:,~s.completed)=NaN; s.power(:,~s.completed)=NaN;
s.seed=seed; s.o=o; s.pending_days=days(~s.completed(days));
end

function matches=csv_boundary_matches(actual,expected)
% CSV decimal export may round power; discrete states and elapsed hours are exact.
actual=sortrows(actual,'Generator');
fields={'Day','Generator','initial_status','initial_up_time','initial_down_time'};
matches=isequaln(actual(:,fields),expected(:,fields)) && ...
    all(abs(actual.initial_power-expected.initial_power)<=1e-9);
end
