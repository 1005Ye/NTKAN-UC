%% Optional: regenerate a fresh rolling dataset; bundled published labels already exist.
SYSTEM='118';
ROOT=fileparts(mfilename('fullpath'));addpath(fullfile(ROOT,'matlab'),'-begin');
OUTPUT_DIR=fullfile(ROOT,'runs','regenerated_labels',SYSTEM);
o=uc_options(struct('case_dir',fullfile(ROOT,'datasets',SYSTEM,'network'), ...
    'load_file',fullfile(ROOT,'datasets',SYSTEM,'labels','total_load_24.csv'), ...
    'initial_state_policy','previous_day_terminal','threads',4,'seed',2026,'fallback',false, ...
    'allow_load_shedding',false,'verbose',0,'resume_labels',false));
generate_uc_labels(SYSTEM,fullfile(ROOT,'datasets',SYSTEM,'network'),OUTPUT_DIR,o);
% Alternate optimal solutions / Gurobi versions may produce different labels.
