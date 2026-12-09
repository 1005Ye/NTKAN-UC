# Portability changes and validation scope

The final model is not redesigned for this release. Model/KAN/structured head, physics residuals, residual-NTK/EMA updates, binary capacity feedback, conditional power supervision, trajectory/reachability repair and shortlist logic are copied from the final unified source.

Changes are confined to:

- `src/settings.py`: repository-relative paths.
- `src/runner.py`: bundled teacher location, dataset directory, a filename-based source hash inventory, and the portable teacher dataset-hash dictionary comparison. No optimizer, objective, forward computation, feedback, masking or update schedule is changed.
- Student/teacher checkpoint **metadata**: remove local paths, normalize dataset identities for the curated release. Model tensors, encoder and selected epoch/config values are preserved exactly. Source SHA256 and tensor-equality records identify the originals.
- `label_config.json`: path-bearing export metadata removed; physical option values retained. All included label CSVs are byte-identical. PTDF CSV is reversibly gzipped, verified after decompression.
- MATLAB dispatch functions are copied from the final solver and native fixed-U/v3 implementation. `method_dispatch.m` is extracted verbatim from the measured runner. New root-level MATLAB entry only supplies relative paths and file-based predictions; it is not a new timing experiment.

The packaged students remain the already selected epochs41/53. Retraining produces new Top3 validation candidates; full58-day validation dispatch and the original lexicographic failure-count/BCE/epoch rule are required before selecting any new candidate. Do not select a newly trained model using archived73-day outcomes or cost. This release ships the original frozen model to reproduce its inference and dispatch without requiring new selection.

Bundled teachers are frozen artifacts; RUN_01_TRAIN retrains students only. Fresh label regeneration uses the rolling initial-state solver; it may produce alternate optimal schedules. Reproduction is based on the bundled labels and hashes.

Checkpoints are tensor-equal to their sources. The release preflight verifies365-day shapes, source identities, normalization fitted on1–234, model loading and a forward pass. Release replay compares the saved daily raw/v2 predictions against the original measured-run MAT for selected cases. Real MATLAB/Gurobi re-solving is not part of packaging; original completed audited results are included separately. See `provenance/release_checks.json` for checks actually executed.
