"""Base experiment class and config dataclass."""

from __future__ import annotations

import datetime
import os
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field
from typing import Sequence

import numpy as np
import pandas as pd
import keras

from src.data.loader import DataBundle
from src.training.trainer import Trainer


@dataclass
class ExperimentConfig:
    """Hyperparameters shared across all experiments. Each experiment subclass sets defaults."""
    exp_id: str
    name: str
    embedding_dim: int = 32
    tower_units: tuple = (64, 32)
    dropout_rate: float = 0.2
    temperature: float = 0.07
    batch_size: int = 256
    epochs: int = 30
    learning_rate: float = 1e-3
    patience: int = 5
    eval_ks: tuple = (5, 10, 20)
    random_seed: int = 42
    # Feature flags — control what load_movielens() computes
    with_genres: bool = False
    with_history: bool = False
    max_hist_len: int = 50
    with_text_embs: bool = False
    # Genre projection dimension (exp_02+)
    genre_proj_dim: int = 16
    # History projection dimension (exp_03+)
    hist_proj_dim: int = 32
    # Transformer params (exp_04)
    num_transformer_heads: int = 4
    transformer_ff_dim: int = 64
    num_transformer_layers: int = 2
    # Text embedding params (exp_05+)
    text_emb_dim: int = 384
    item_proj_dims: tuple = (64,)


class BaseExperiment(ABC):
    """
    Abstract base class for all Two-Tower experiments.

    Subclasses must:
        1. Set `config` as a class-level ExperimentConfig instance.
        2. Implement `build_model(bundle)` → (model, user_tower, item_tower).
        3. Implement `get_dataset(df, bundle, shuffle)` → tf.data.Dataset.
        4. Implement `get_item_inputs(bundle)` → array or list of arrays.
        5. Implement `get_user_inputs(user_ids, bundle)` → array or list of arrays.

    Usage:
        exp = MyExperiment(data_dir="data", run_dir="data/experiments/exp01/20250101T000000")
        metrics = exp.run()
    """

    config: ExperimentConfig  # set at class level in each subclass

    def __init__(self, data_dir: str, run_dir: str):
        self.data_dir = data_dir
        self.run_dir = run_dir

    def load_data(self) -> DataBundle:
        """Load and preprocess data with flags from config."""
        from src.data.loader import load_movielens
        return load_movielens(
            data_dir=self.data_dir,
            rating_threshold=3.5,
            val_split=0.1,
            test_split=0.1,
            random_seed=self.config.random_seed,
            with_genres=self.config.with_genres,
            with_history=self.config.with_history,
            max_hist_len=self.config.max_hist_len,
            with_text_embs=self.config.with_text_embs,
        )

    @abstractmethod
    def build_model(self, bundle: DataBundle) -> tuple:
        """
        Build and compile the TwoTowerModel for this experiment.

        Returns:
            (model, user_tower, item_tower)
        """
        ...

    @abstractmethod
    def get_dataset(self, df: pd.DataFrame, bundle: DataBundle, shuffle: bool):
        """Build a tf.data.Dataset for the given split."""
        ...

    @abstractmethod
    def get_item_inputs(self, bundle: DataBundle):
        """
        Return input(s) for item_tower.predict() covering all items.
        Single input: return array directly.
        Multiple inputs: return list of arrays.
        """
        ...

    @abstractmethod
    def get_user_inputs(self, user_ids: np.ndarray, bundle: DataBundle):
        """
        Return input(s) for user_tower.predict() for the given user_ids.
        Single input: return array directly.
        Multiple inputs: return list of arrays.
        """
        ...

    def run(self) -> dict:
        """
        Orchestrate the full experiment lifecycle:
            1. Load data
            2. Build model
            3. Build train/val datasets
            4. Train
            5. Evaluate on test set
            6. Save artifacts

        Returns:
            Dict of test-set ranking metrics.
        """
        import tensorflow as tf
        tf.random.set_seed(self.config.random_seed)
        np.random.seed(self.config.random_seed)

        print(f"\n{'=' * 60}")
        print(f"  Experiment {self.config.exp_id}: {self.config.name}")
        print(f"  Run dir: {self.run_dir}")
        print(f"{'=' * 60}")

        bundle = self.load_data()
        model, user_tower, item_tower = self.build_model(bundle)

        train_ds = self.get_dataset(bundle.train_df, bundle, shuffle=True)
        val_ds = self.get_dataset(bundle.val_df, bundle, shuffle=False)

        config_dict = asdict(self.config)
        # Convert tuple fields to lists for JSON serialization
        config_dict["tower_units"] = list(config_dict["tower_units"])
        config_dict["eval_ks"] = list(config_dict["eval_ks"])
        config_dict["item_proj_dims"] = list(config_dict["item_proj_dims"])

        trainer = Trainer(
            model=model,
            user_tower=user_tower,
            item_tower=item_tower,
            config_dict=config_dict,
            run_dir=self.run_dir,
            eval_ks=self.config.eval_ks,
        )

        history = trainer.fit(train_ds, val_ds)

        metrics = trainer.evaluate(
            test_df=bundle.test_df,
            get_item_inputs_fn=lambda: self.get_item_inputs(bundle),
            get_user_inputs_fn=lambda u: self.get_user_inputs(u, bundle),
        )

        trainer.save_artifacts(history, metrics)

        print(f"\nTest metrics for {self.config.name}:")
        for k, v in metrics.items():
            print(f"  {k}: {v:.4f}")

        return metrics
