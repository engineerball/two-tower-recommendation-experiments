"""Trainer: wraps model.fit(), evaluation, and artifact saving."""

from __future__ import annotations

import json
import os
import subprocess
from typing import Callable, Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import keras

from src.training.metrics import evaluate_ranking


def _git_commit_hash() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL
        ).decode().strip()
    except Exception:
        return "unknown"


class Trainer:
    """
    Orchestrates training, evaluation, and artifact saving for one experiment run.

    Args:
        model: Compiled TwoTowerModel (or subclass) ready for model.fit().
        user_tower: The user sub-tower (saved separately as user_tower.keras).
        item_tower: The item sub-tower (saved separately as item_tower.keras).
        config_dict: Flat dict of experiment hyperparameters (saved as config.json).
        run_dir: Directory where all artifacts for this run are written.
        eval_ks: Cutoff values for Recall@K and NDCG@K.
    """

    def __init__(
        self,
        model: keras.Model,
        user_tower: keras.Model,
        item_tower: keras.Model,
        config_dict: dict,
        run_dir: str,
        eval_ks: Sequence[int] = (5, 10, 20),
    ):
        self.model = model
        self.user_tower = user_tower
        self.item_tower = item_tower
        self.config_dict = config_dict
        self.run_dir = run_dir
        self.eval_ks = eval_ks
        os.makedirs(run_dir, exist_ok=True)

    def fit(self, train_ds, val_ds) -> dict:
        """
        Run model.fit() with EarlyStopping + ReduceLROnPlateau.

        Returns:
            Training history dict from Keras.
        """
        callbacks = [
            keras.callbacks.EarlyStopping(
                monitor="val_loss",
                patience=self.config_dict.get("patience", 5),
                restore_best_weights=True,
            ),
            keras.callbacks.ReduceLROnPlateau(
                monitor="val_loss",
                factor=0.5,
                patience=2,
                min_lr=1e-5,
                verbose=1,
            ),
            keras.callbacks.CSVLogger(
                os.path.join(self.run_dir, "training_log.csv"),
                append=False,
            ),
        ]

        history = self.model.fit(
            train_ds,
            validation_data=val_ds,
            epochs=self.config_dict.get("epochs", 30),
            callbacks=callbacks,
            verbose=1,
        )
        return history.history

    def evaluate(
        self,
        test_df: pd.DataFrame,
        get_item_inputs_fn: Callable,
        get_user_inputs_fn: Callable,
    ) -> dict:
        """
        Compute Recall@K and NDCG@K on the test set.

        Args:
            test_df: Test DataFrame with user_idx and movie_idx columns.
            get_item_inputs_fn: Callable() → inputs for item_tower.predict().
            get_user_inputs_fn: Callable(user_ids_arr) → inputs for user_tower.predict().

        Returns:
            Dict of metric_name → float.
        """
        print("Evaluating on test set...")
        return evaluate_ranking(
            self.user_tower,
            self.item_tower,
            test_df,
            get_item_inputs_fn=get_item_inputs_fn,
            get_user_inputs_fn=get_user_inputs_fn,
            ks=self.eval_ks,
        )

    def save_artifacts(self, history: dict, metrics: dict) -> None:
        """
        Save all artifacts for this run:
            config.json              — hyperparameters + git hash
            metrics.json             — test-set ranking metrics
            training_curves.png      — loss and accuracy plots
            architecture_user.png    — user tower graph diagram
            architecture_item.png    — item tower graph diagram
            user_tower.keras         — user sub-tower weights
            item_tower.keras         — item sub-tower weights

        training_log.csv is written incrementally by CSVLogger during fit().
        """
        # config.json
        config_out = {**self.config_dict, "git_commit": _git_commit_hash()}
        with open(os.path.join(self.run_dir, "config.json"), "w") as f:
            json.dump(config_out, f, indent=2, default=str)

        # metrics.json
        with open(os.path.join(self.run_dir, "metrics.json"), "w") as f:
            json.dump(metrics, f, indent=2)

        # training_curves.png
        epochs_ran = range(1, len(history["loss"]) + 1)
        fig, axes = plt.subplots(1, 2, figsize=(12, 4))

        axes[0].plot(epochs_ran, history["loss"], label="train")
        axes[0].plot(epochs_ran, history["val_loss"], label="val")
        axes[0].set_title("In-batch Softmax Loss")
        axes[0].set_xlabel("Epoch")
        axes[0].set_ylabel("Loss")
        axes[0].legend()

        axes[1].plot(epochs_ran, history["top1_acc"], label="train")
        axes[1].plot(epochs_ran, history["val_top1_acc"], label="val")
        axes[1].set_title("In-batch Top-1 Accuracy")
        axes[1].set_xlabel("Epoch")
        axes[1].set_ylabel("Accuracy")
        axes[1].legend()

        exp_name = self.config_dict.get("name", "Experiment")
        plt.suptitle(f"{exp_name} — Training Curves", fontsize=13, fontweight="bold")
        plt.tight_layout()
        plt.savefig(os.path.join(self.run_dir, "training_curves.png"), dpi=120)
        plt.close()

        # Architecture diagrams
        for tower, name in [(self.user_tower, "user"), (self.item_tower, "item")]:
            try:
                keras.utils.plot_model(
                    tower,
                    to_file=os.path.join(self.run_dir, f"architecture_{name}.png"),
                    show_shapes=True,
                    show_layer_names=True,
                    show_layer_activations=True,
                    rankdir="TB",
                    dpi=120,
                )
            except Exception as e:
                print(f"Warning: could not save {name} tower architecture diagram: {e}")

        # Tower weights
        self.user_tower.save(os.path.join(self.run_dir, "user_tower.keras"))
        self.item_tower.save(os.path.join(self.run_dir, "item_tower.keras"))

        print(f"\nArtifacts saved to: {self.run_dir}")
        for fname in sorted(os.listdir(self.run_dir)):
            path = os.path.join(self.run_dir, fname)
            print(f"  {fname}  ({os.path.getsize(path):,} bytes)")
