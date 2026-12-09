function summary = generate_uc_labels(system,data_dir,output_dir,options)
% Generate labels with the same hard formulation as the dispatch benchmark.
% Rolling policy carries audited U/P and actual elapsed hours across days.
if nargin<4, options=struct(); end
o=uc_options(options); c=load_uc_case(system,data_dir,o);
assert(~isempty(c.loads),'Provide options.load_file (24 by days)');
assert(~strcmp(char(java.io.File(data_dir).getCanonicalPath()), ...
               char(java.io.File(output_dir).getCanonicalPath())), ...
    'Choose a new label output directory');
assert(~o.allow_load_shedding,'Hard-label generation requires no load shedding');
N=size(c.loads,2); days=1:N;
if ~isempty(o.days), days=o.days(:)'; end
assert(all(days>=1 & days<=N & days==round(days)) && numel(unique(days))==numel(days));
rolling=strcmp(o.initial_state_policy,'previous_day_terminal');
export_daily=rolling || ~isempty(c.initial_by_day);
if rolling
    assert(isequal(days,1:numel(days)), ...
        'Rolling labels require chronological days 1:N or a contiguous prefix');
end
checkpoint_file=fullfile(output_dir,'label_checkpoint.mat');
if isfile(checkpoint_file) && o.resume_labels
    saved=uc_resume_labels(c,o,checkpoint_file);
    c=saved.c; state=saved.state; power=saved.power; completed=saved.completed;
    rows=saved.rows; initial_rows=saved.initial_rows;
    initialization=saved.initialization; seed=saved.seed; days=saved.pending_days;
    if saved.reconstructed_initial_rows
        fprintf('Recovered missing initial-state table from the saved seed and completed U/P; existing CSV history verified.\n');
    end
    fprintf('Resuming %d completed label days from checkpoint.\n',sum(completed));
    if ~isempty(days), fprintf('Next label day: %d\n',days(1)); end
    assert(all(completed) || ~isfile(fullfile(output_dir,'state.csv')), ...
        'Formal state.csv exists but the checkpoint is incomplete; check the output directory');
    if all(completed) && final_exports_complete(output_dir,export_daily)
        fprintf('All label days and exports are complete; no solving or rewriting needed.\n');
        summary=struct2table(rows); return;
    end
else
    if ~isfolder(output_dir), mkdir(output_dir); end
    for filename={'state.csv','power.csv','partial_state.csv','label_checkpoint.mat', ...
                  'initialization_record.json','initial_conditions.csv', ...
                  'initial_conditions_by_day.csv','label_solver_status.csv','label_config.json'}
        assert(~isfile(fullfile(output_dir,filename{1})), ...
            'Existing label output: enable resume_labels with a valid checkpoint, or choose a fresh directory (%s)',filename{1});
    end
    if rolling
        [c,initialization]=bootstrap_initial_state(c,o);
    else
        initialization=struct('source','dataset_static_or_daily_boundary','successful',true);
    end
    seed=initial_conditions_table(c,1);
    state=nan(c.G*c.T,N); power=state;
    completed=false(1,N); rows=struct([]); initial_rows=seed([],:);
    write_checkpoint(output_dir,c,o,state,power,completed,rows,initial_rows,initialization,seed);
end
write_json(fullfile(output_dir,'initialization_record.json'),initialization);
writetable(seed(:,3:end),fullfile(output_dir,'initial_conditions.csv'));
write_progress(output_dir,state,rows,initial_rows,export_daily);
if ~initialization.successful
    write_metadata(output_dir,c,o,completed,initialization);
    warning('Initial operating point is infeasible; no label days were attempted');
    summary=table(); return;
end
for day=days
    if ~rolling, c=uc_case_for_day(c,day); end
    initial_rows=[initial_rows;initial_conditions_table(c,day)]; %#ok<AGROW>
    D=c.rate*c.loads(:,day)';
    [r,sol]=solve_uc_day(c,D,"cold",[],o); r.Day=day;
    rows=[rows;r]; %#ok<AGROW>
    if r.StrictFeasible
        state(:,day)=round(sol.U(:)); power(:,day)=sol.P(:); completed(day)=true;
        if rolling, c=advance_initial_state(c,sol.U,sol.P); end
    end
    write_checkpoint(output_dir,c,o,state,power,completed,rows,initial_rows,initialization,seed);
    write_progress(output_dir,state,rows,initial_rows,export_daily);
    fprintf('Label day %d: %s; audited feasible=%d\n',day,r.Status,r.StrictFeasible);
    if rolling && ~r.StrictFeasible
        warning('Rolling chain stopped on day %d; later boundaries are unknown',day);
        break;
    end
end
if all(completed)
    names=cellstr("Day"+string(1:N));
    writetable(array2table(state,'VariableNames',names),fullfile(output_dir,'state.csv'));
    writetable(array2table(power,'VariableNames',names),fullfile(output_dir,'power.csv'));
    writetable(array2table(c.loads,'VariableNames',names),fullfile(output_dir,'total_load_24.csv'));
    copyfile(fullfile(data_dir,'gen.csv'),fullfile(output_dir,'gen.csv'));
    copyfile(fullfile(data_dir,'price.csv'),fullfile(output_dir,'price.csv'));
end
write_metadata(output_dir,c,o,completed,initialization);
summary=struct2table(rows);
end

function write_checkpoint(output_dir,c,o,state,power,completed,rows,initial_rows,initialization,seed)
% Finish writing a same-directory temporary MAT before replacing the checkpoint.
pending=fullfile(output_dir,'label_checkpoint.pending.mat');
save(pending,'state','power','completed','rows','initial_rows','initialization','c','o','seed','-v7');
[ok,message]=movefile(pending,fullfile(output_dir,'label_checkpoint.mat'),'f');
assert(ok,'Cannot publish label checkpoint: %s',message);
end

function complete=final_exports_complete(output_dir,export_daily)
names={'state.csv','power.csv','total_load_24.csv','gen.csv','price.csv', ...
    'label_solver_status.csv','label_config.json','initial_conditions.csv','initialization_record.json'};
if export_daily, names{end+1}='initial_conditions_by_day.csv'; end
complete=all(cellfun(@(name)isfile(fullfile(output_dir,name)),names));
if ~complete, return; end
% An interrupted final JSON write is repaired from the verified MAT checkpoint.
try
    metadata=jsondecode(fileread(fullfile(output_dir,'label_config.json')));
    complete=isfield(metadata,'all_days_feasible') && metadata.all_days_feasible;
catch
    complete=false;
end
end

function write_progress(output_dir,state,rows,initial_rows,export_daily)
if ~isempty(rows)
    writetable(struct2table(rows),fullfile(output_dir,'label_solver_status.csv'));
end
if export_daily
    writetable(initial_rows,fullfile(output_dir,'initial_conditions_by_day.csv'));
end
writematrix(state,fullfile(output_dir,'partial_state.csv'));
end

function write_metadata(output_dir,c,o,completed,initialization)
if isinf(o.max_switches), o.max_switches=-1; end
meta=struct('system',c.system,'source_data_dir',c.data_dir, ...
    'source_case_dir',c.case_dir,'source_load_file',c.load_file,'options',o, ...
    'initial_state_policy',c.initial_state_policy,'initialization',initialization, ...
    'effective_startup_cost',c.startup,'startup_cost_source',c.startup_source, ...
    'effective_shutdown_cost',c.shutdown,'shutdown_cost_source',c.shutdown_source, ...
    'completed',completed,'all_days_feasible',all(completed), ...
    'model_version','hard_uc_v2_rolling_20261130', ...
    'label_rule','audited feasible incumbent; see actual gap and bound', ...
    'terminal_rule','truncated within day; rolling generation carries remaining obligations into next day');
daily=fullfile(output_dir,'initial_conditions_by_day.csv');
if isfile(daily), meta.initial_conditions_sha256=uc_file_hash(daily); end
write_json(fullfile(output_dir,'label_config.json'),meta);
end

function write_json(path,value)
f=fopen(path,'w','n','UTF-8'); assert(f>=0);
cleanup=onCleanup(@()fclose(f)); %#ok<NASGU>
fprintf(f,'%s',jsonencode(value,PrettyPrint=true));
end
