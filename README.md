# NTKAN-UC: final unified model and datasets

KAN teacher → structured dual-head student → residual-NTK weighting with fitting-only capacity feedback → legal trajectory repair → fixed-commitment economic dispatch, with certificate-guided repair on difficult cases.

This release packages the final **same-module** model for IEEE118 and Polish2383. Both use local initial-state residual features, a 25-class single-transition commitment head, conditional true-power supervision (lambdaP=1), and NTK+capacity feedback. Final frozen students: **118 epoch41**, **2383 epoch53**, seed2026. Portable checkpoint metadata is rebuilt to remove machine paths; every original model tensor is exactly preserved (see `provenance/checkpoint_tensor_identity.json`).

## Quick start: open files and click Run

Install the Python dependencies from `requirements.txt` in your PyCharm environment. CUDA is optional for inference; the original experiments used PyTorch2.10/CUDA12.6 and RTX4080SUPER.

1. **RUN_00_CHECK.py** — verifies all published labels and frozen models, decompresses PTDF CSVs, runs a forward check. No training/solver call.
2. **RUN_02_PREDICT.py** — exports frozen raw neural probabilities, power fractions, binary U and v2 repaired trajectories for days293–365. Change `SYSTEMS`, `DAYS` at the top if desired.
3. **RUN_03_DISPATCH.m** — open locally in MATLAB and click Run. Requires configured **Gurobi MATLAB API and YALMIP**. Compares cold full UC, fixed raw U feasibility, and final repaired-U economic dispatch; invokes certificate repair only on the prescribed difficult cases. No full-UC fallback is counted as method success.
4. **RUN_04_SUMMARIZE.py** — reports only actually completed 73-day results, with total costs, cost gaps, raw violation rate, final strict feasibility.

For student retraining, separately click **RUN_01_TRAIN.py**. It uses bundled frozen teachers and produces validation Top3 checkpoints for fixed and NTK+feedback groups. It does not automatically replace the published frozen models. Optional **RUN_GENERATE_LABELS.m** generates a new rolling dataset in a fresh runs folder; no regeneration is required to use the included data.

Each step is separate. Paths derive from the repository root; Windows, Linux/WSL and a different user home are supported. For MATLAB against WSL data, open this same checkout through its WSL share. No Python-to-MATLAB terminal command is required.

## Data

`datasets/<system>/labels` contains all **365 days**: unit status labels, actual dispatch labels (MW), total hourly demand, generator/cost tables, static initial boundary, **observed daily initial conditions**, and solver status. Day1–234 fitting;235–292 validation;293–365 frozen chronological re-evaluation. The final73-day period had historical exposure during earlier research; no retuning is performed in this release.

Matrix CSV columns: Day1…Day365; rows are hour-major and generator-fast: hour1/gen1…genG, hour2/gen1…genG, etc. `total_load_24.csv` is24×365. Daily initial conditions identify Day and Generator explicitly. `gen.csv` row order is the generator identity throughout. Power supervision parses **fit days1–234 only**.

`datasets/<system>/network` provides bus, branch, generator and cost data plus **losslessly gzipped PTDF**. RUN_00_CHECK restores and SHA256-verifies the exact original CSV; the uncompressed2383 file is deliberately gitignored because it exceeds Git's single-file limit. The evaluated scope is the exported **zero-phase-shift DC/PTDF model**, 5% reserve, daily switching limit1, no load shedding, audit MW tolerance1e-4 and logic tolerance1e-5. There is **no PTDF training loss**. Line constraints are enforced during dispatch and audit.

## Models and interpretation

`models/<system>/student.pt`: frozen final method. `fixed.pt`: same-architecture fixed-weight control,118epoch29/2383epoch32. `teacher.pt`: exact frozen KAN weights used in student training. The larger2383 teacher is stored as16MiB chunks; RUN_00_CHECK reconstructs and SHA256-verifies the exact file automatically. Run this check before retraining students. Teacher training is not rerun by the student entry; this release uses the supplied teachers. Fixed group retains the same auxiliary losses but disables adaptive weights and capacity-feedback gains. Thus the comparison evaluates **NTK+feedback as a combination**.

Raw dispatch feasibility fixes neural U and lets the solver optimize P; it is not direct feasibility of the unmodified neural U/P. v2 necessary checks alone are not full dispatch feasibility. Economic dispatch optimizes P within all modeled hard constraints. Failed dispatches remain failures.

## Archived measured evidence

The included results are preserved outputs from the completed experiment, not outputs of the packaging process. Raw feasible days:11870/73,238372/73. Final audited feasibility:73/73 on both. All failures remain in the daily table. The final model is not claimed to beat fixed weights in both systems (118ties at70/73;2383fixed70/73 vs combined72/73).

Archived resident-service daily mean costs:118 cold1,192,410.55 vs method1,192,628.62;2383 cold17,305,071.28 vs method17,606,756.24. Mean/maximum online wall times(s):118cold1.6823/2.0917,method0.2526/0.6207;2383cold33.0898/39.5823,method7.0611/14.0204. The new portable file-based dispatch runner does **not** reproduce this timing protocol; timing claims must use the archived scope including inference, repair, dispatch and audit, excluding one-time setup. Gurobi cost is the saved feasible incumbent, not a claim of zero-gap global optimality.

No external baseline numbers are manufactured or replaced by this release. Training histories and the final method's audited daily results are included; unrelated exploration directories, chat notes, MATLAB/Gurobi binaries and licenses are excluded.

## Provenance

`provenance/dataset_identity.json` identifies every published label CSV and decompressed PTDF. `checkpoint_tensor_identity.json` maps original frozen checkpoint SHA256 to portable checkpoint SHA256, proving exact tensor equality. Code changes from original computation sources are documented in `docs/PORTABILITY.md`. A manifest lists release files. Original experiment outputs remain unchanged outside this release.

## Third-party dependencies

Install PyTorch, NumPy, SciPy, pandas, MATLAB, YALMIP and Gurobi separately under their own licenses. No solver license or proprietary solver binary is redistributed. Network data are derived from the IEEE118/Polish2383 benchmark exports used by this project; upstream MATPOWER case attribution and terms continue to apply. This snapshot does not assign a new license to third-party data or software.
