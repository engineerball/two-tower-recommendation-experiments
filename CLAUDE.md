# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project

Two-Tower Recommendation system using MovieLens Small dataset.
Notebooks in `notebooks/` (nb01-nb07); refactored Python experiments in `src/`.

## Directory Layout

```
data/
  raw/          # downloaded MovieLens zip + CSVs
  processed/    # cached files: item_text_embeddings.npy

output/
  experiments/  # run artifacts: exp01/20250317T143022/{config,metrics,...}
  reports/      # generated HTML report
```

## Running Experiments

```bash
# Run a single experiment
uv run src/run.py --exp 07

# Run multiple experiments
uv run src/run.py --exp 03,07

# Run all 7 experiments
uv run src/run.py --exp all

# Generate HTML results report
uv run src/report.py
# opens output/reports/index.html
```

## Experiment Artifact Layout

Each run saves to `output/experiments/exp{ID}/{timestamp}/`:

- `config.json` — full hyperparameters + git commit hash
- `metrics.json` — test-set Recall@K and NDCG@K
- `training_log.csv` — per-epoch loss/accuracy
- `training_curves.png` — loss and accuracy plots
- `user_tower.keras` / `item_tower.keras` — trained tower weights

## src/ Structure

```
src/
  data/loader.py          # load_movielens() -> DataBundle
  layers/pooling.py       # MaskedMeanPool
  layers/transformer.py   # TransformerBlock, TransformerHistoryEncoder
  models/base.py          # BaseTwoTowerModel (shared train/test step)
  training/metrics.py     # recall_at_k, ndcg_at_k, evaluate_ranking
  training/trainer.py     # Trainer: fit + save_artifacts
  experiments/base.py     # BaseExperiment ABC + ExperimentConfig
  experiments/exp_01-07.py
  run.py                  # CLI entry point
  report.py               # HTML report generator
```

## The development workflow

- This repo uses uv for version control
    - Add new dependencies with: uv add <dependency>
    - Run code with: uv run <python script>
- Prototyping process:
    - Start all new implementations in `notebooks/` folder by creating Jupyter notebooks
    - Iterate on data transformations and model architecture in notebooks
    - Once confident in the approach, refactor code into Python scripts in `src/` folder
- Notebook Conventions (based on existing notebooks):
    - IMPORTANT: Always add new cells at the BOTTON of the notebook
    - Use markdown cells to document your thinking process between code cells
    - Define key paramters (e.g., CATEGORY, BASTCH_SIZE) as constats at the very beginning
    -  use descriptive markdown cells before major sections (e.g., "## Load Data", "## Build Sequences")
    - Log key statistics throughout processing (e.g., data shape, processing time)
    - Save intermediate outputs to `output/` directory with descriptive filenames
    - Include verification steps after saving data (load and check a sample)
    - Document data filtering decisions with before/after statistics

## Dependencies

- Tensorflow
- Keras