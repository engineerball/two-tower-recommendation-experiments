"""Experiment 01: ID-only baseline (user ID embedding + item ID embedding)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import tensorflow as tf
import keras
from keras import layers

from src.data.loader import DataBundle
from src.experiments.base import BaseExperiment, ExperimentConfig
from src.models.base import BaseTwoTowerModel

CONFIG = ExperimentConfig(
    exp_id="01",
    name="ID Baseline",
)


def _build_tower(num_entities: int, embedding_dim: int, tower_units: tuple,
                 dropout_rate: float, name: str) -> keras.Model:
    """Single tower: ID → embedding → MLP → L2-normalized vector."""
    inp = keras.Input(shape=(1,), dtype=tf.int32, name=f"{name}_id")
    x = layers.Embedding(num_entities, embedding_dim, name=f"{name}_emb")(inp)
    x = layers.Flatten()(x)
    for units in tower_units:
        x = layers.Dense(units, activation="relu")(x)
        x = layers.Dropout(dropout_rate)(x)
    x = layers.Dense(embedding_dim)(x)
    x = layers.UnitNormalization(axis=-1, name=f"{name}_vec")(x)
    return keras.Model(inp, x, name=f"{name}_tower")


class TwoTowerModel(BaseTwoTowerModel):
    def call(self, inputs, training=False):
        user_ids, item_ids = inputs
        user_vec = self.user_tower(user_ids, training=training)
        item_vec = self.item_tower(item_ids, training=training)
        return tf.matmul(user_vec, item_vec, transpose_b=True) / self.temperature


def _make_dataset(df: pd.DataFrame, config: ExperimentConfig,
                  shuffle: bool, random_seed: int) -> tf.data.Dataset:
    user_ids = df["user_idx"].values.astype(np.int32)
    item_ids = df["movie_idx"].values.astype(np.int32)
    labels = np.zeros(len(df), dtype=np.float32)
    ds = tf.data.Dataset.from_tensor_slices(((user_ids, item_ids), labels))
    if shuffle:
        ds = ds.shuffle(buffer_size=len(df), seed=random_seed)
    return ds.batch(config.batch_size).prefetch(tf.data.AUTOTUNE)


class Experiment(BaseExperiment):
    config = CONFIG

    def build_model(self, bundle: DataBundle):
        user_tower = _build_tower(
            bundle.num_users, self.config.embedding_dim,
            self.config.tower_units, self.config.dropout_rate, "user"
        )
        item_tower = _build_tower(
            bundle.num_movies, self.config.embedding_dim,
            self.config.tower_units, self.config.dropout_rate, "item"
        )
        model = TwoTowerModel(user_tower, item_tower, self.config.temperature)
        model.compile(optimizer=keras.optimizers.Adam(self.config.learning_rate))
        return model, user_tower, item_tower

    def get_dataset(self, df: pd.DataFrame, bundle: DataBundle, shuffle: bool):
        return _make_dataset(df, self.config, shuffle, self.config.random_seed)

    def get_item_inputs(self, bundle: DataBundle):
        return np.arange(bundle.num_movies, dtype=np.int32)

    def get_user_inputs(self, user_ids: np.ndarray, bundle: DataBundle):
        return user_ids
