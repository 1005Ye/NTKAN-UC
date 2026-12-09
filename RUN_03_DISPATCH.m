%% Click Run in MATLAB after RUN_00_CHECK.py and RUN_02_PREDICT.py.
SYSTEMS={'118','2383'};
DAYS=293:365;
RUN_TAG='frozen_seed2026';
ROOT=fileparts(mfilename('fullpath'));addpath(fullfile(ROOT,'matlab'),'-begin');
assert(exist('gurobi','file')~=0 && exist('yalmip','file')~=0,'Install and configure Gurobi MATLAB API and YALMIP.');
for si=1:numel(SYSTEMS)
    system=SYSTEMS{si};network=fullfile(ROOT,'datasets',system,'network');
    assert(isfile(fullfile(network,'ptdf.csv')),'Run RUN_00_CHECK.py first.');
    options=uc_options(struct('case_dir',network,'threads',4,'seed',2026,'time_limit',600,'mip_gap',.005,'verbose',0,'fallback',false,'allow_load_shedding',false));
    c=load_uc_case(system,fullfile(ROOT,'datasets',system,'labels'),options);
    input=fullfile(ROOT,'runs',RUN_TAG,'predictions',system);out=fullfile(ROOT,'runs',RUN_TAG,'dispatch',system);
    if ~isfolder(out),mkdir(out);end
    rows=struct([]);
    for day=DAYS
        file=fullfile(out,sprintf('day_%03d.mat',day));
        if isfile(file),saved=load(file,'row');rows=[rows;saved.row];continue;end %#ok<AGROW>
        pred=load(fullfile(input,sprintf('day_%03d.mat',day)));daily=uc_case_for_day(c,day);D=daily.rate*daily.loads(:,day)';
        assert(max(abs(sum(D,1)-pred.demand))<1e-6 && isequal(daily.u0(:),pred.initial_status(:)));
        [cold_record,cold_sol]=solve_uc_day(daily,D,'cold',[],options);
        [raw_record,raw_sol]=solve_fixed_native(daily,D,double(pred.input_raw),options);
        [final_record,final_sol,v3,parts]=method_dispatch(daily,D,pred,options);
        row=struct('System',system,'Day',day,'ColdStrictFeasible',cold_record.StrictFeasible,'RawStrictFeasible',raw_record.StrictFeasible, ...
            'FinalStrictFeasible',final_record.StrictFeasible,'ColdCost',cold_record.Objective,'FinalCost',final_record.Objective,'V3Called',parts.V3Called,'FullUCFallback',false);
        save(file,'row','cold_record','cold_sol','raw_record','raw_sol','final_record','final_sol','v3','parts','pred','-v7');rows=[rows;row]; %#ok<AGROW>
        fprintf('%s day %d: raw=%d final=%d\n',system,day,row.RawStrictFeasible,row.FinalStrictFeasible);
    end
    writetable(struct2table(rows),fullfile(out,'by_day.csv'));
end
% File-based batch runner. Do not report this runtime as the original resident-service online timing.
