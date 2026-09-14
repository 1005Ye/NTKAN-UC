# NTKAN-UC

Training code and datasets used to produce the final IEEE 118-bus and Polish 2383-bus results reported in the associated paper.

Only the proposed NTKAN model is included. Baseline models, alternative development versions, robustness-scenario copies, plotting scripts, generated predictions, logs, and caches are excluded.

## Repository structure

```text
NTKAN_UC_GitHub/
|-- README.md
|-- 118/
|   |-- train.py
|   `-- data/
|       |-- gen.csv
|       |-- bus.csv
|       |-- price.csv
|       |-- all_busloads.csv
|       `-- state.csv
`-- 2383/
    |-- train.py
    `-- data/
        |-- gen.csv
        |-- price.csv
        |-- total_load_24.csv
        `-- state.csv
```

`118/train.py` is the training and evaluation entry point for the IEEE 118-bus experiment.

`2383/train.py` is the self-contained training and evaluation entry point for the final Polish 2383-bus experiment. It includes the KAN Teacher, dual-head student, checkpoint, and output-format definitions required by the workflow.

## Requirements

- Python 3.10 or later
- NumPy
- pandas
- PyTorch

Install the dependencies with:

```bash
python -m pip install numpy pandas torch
```

A CUDA-enabled PyTorch installation is recommended, especially for the Polish 2383-bus experiment.

## Dataset split

Both experiments contain 365 consecutive daily samples with 24 hourly periods. The first 292 days are used for training and the final 73 days are used for chronological testing. Dataset files are read-only; outputs are written to separate `output/` directories.

## IEEE 118-bus experiment

Enter the experiment directory:

```bash
cd 118
```

The optimized IEEE 118-bus student-training workflow uses a fixed KAN Teacher. Place its checkpoint at:

```text
118/pretrained/best_teacher_ieee118_hourly.pth
```

Run the experiment with:

```bash
python train.py
```

Run the validation smoke test with:

```bash
python train.py --smoke-test
```

## Polish 2383-bus experiment

Enter the experiment directory:

```bash
cd 2383
```

Train the KAN Teacher and dual-head student used for the final Polish 2383-bus results with:

```bash
python train.py --force-retrain-teacher --force-retrain-student
```

Run the validation smoke test with:

```bash
python train.py --smoke-test
```

## Checkpoint note

The fixed IEEE 118-bus Teacher checkpoint was not present in the source folders when this release directory was assembled and is therefore not included. To make the IEEE 118-bus experiment fully executable, add the checkpoint above or publish its Teacher-training procedure. The Polish 2383-bus workflow can train both Teacher and student from the included data.

## Code availability statement

The source code will be made publicly available upon acceptance.

## Citation

Please cite the associated paper when using this code or dataset. Full bibliographic information will be added after publication.
