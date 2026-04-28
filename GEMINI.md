# Gemini CLI Project Context: Two-Tower Recommendation

This project implements a Two-Tower Recommendation system using the MovieLens Small dataset. It features a structured experimentation framework for comparing different model architectures and feature sets.

## Project Overview

- **Goal:** Learn joint embeddings for users and items to enable efficient retrieval and recommendation.
- **Architecture:** Two separate neural networks (towers):
    - **User Tower:** Encodes user features (IDs, interaction history).
    - **Item Tower:** Encodes item features (IDs, genres, text metadata).
- **Optimization:** In-batch softmax loss (negative sampling) to maximize the similarity between positive pairs.
- **Evaluation:** Ranking metrics including Recall@K and NDCG@K.

## Core Technologies

- **Language:** Python 3.13+
- **Deep Learning:** TensorFlow 2.18+, Keras 3
- **Data Processing:** Pandas, NumPy, Scikit-learn
- **NLP:** Sentence-Transformers (for item text embeddings)
- **Package Management:** [uv](https://github.com/astral-sh/uv)

## Project Structure

- `src/run.py`: CLI entry point for executing experiments.
- `src/experiments/`: Individual experiment definitions (exp_01 to exp_09). Each implements a specific architecture.
- `src/models/base.py`: `BaseTwoTowerModel` providing custom `train_step` and `test_step` for in-batch loss.
- `src/data/loader.py`: Downloads and preprocesses MovieLens data, including feature engineering (genres, history, text embs).
- `src/training/`:
    - `trainer.py`: Orchestrates training, validation, and artifact saving.
    - `metrics.py`: Implementation of ranking evaluation metrics.
- `src/layers/`: Custom Keras layers (e.g., `MaskedMeanPool`, `TransformerBlock`).
- `output/`:
    - `experiments/`: Artifacts for every run (models, metrics, configs).
    - `reports/`: Generated HTML reports for comparing experiment results.

## Key Commands

### Setup
```bash
# Install dependencies and sync environment
uv sync
```

### Running Experiments
```bash
# Run a specific experiment (e.g., 07)
uv run src/run.py --exp 07

# Run multiple experiments
uv run src/run.py --exp 03,07

# Run all available experiments
uv run src/run.py --exp all
```

### Reporting
```bash
# Generate HTML results report comparing all runs
uv run src/report.py
```

## Development Conventions

1.  **Adding Experiments:** Create a new file in `src/experiments/exp_{id}.py` inheriting from `BaseExperiment`. Add the experiment to `EXPERIMENT_REGISTRY` in `src/run.py`.
2.  **Model Components:** Place reusable layers in `src/layers/` and shared model logic in `src/models/`.
3.  **Data Handling:** Use `DataBundle` for passing around processed data and metadata.
4.  **Artifacts:** Never modify `output/experiments/` manually; let the `Trainer` handle saving.
5.  **Prototyping:**
    - Use Jupyter notebooks for initial exploration and architecture design.
    - Refactor stable code into the `src/` directory for systematic evaluation.
    - Follow the notebook conventions described in `CLAUDE.md` (e.g., add cells at the bottom, document thinking).
