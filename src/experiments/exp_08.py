"""
Experiment 08: Shared Item Embedding + Longer Training.

Builds on exp_07 (Hybrid + ID Bridge) with two changes:
  1. Shared embedding — `hist_item_emb` (user tower) and `item_id_emb` (item tower)
     are the SAME Keras Embedding layer. The contrastive loss now directly aligns
     the user's history representation with the exact same ID space as items,
     eliminating the alignment gap.
  2. Longer training — epochs=50, patience=10, LR=5e-4 to avoid the early-stopping
     underfitting seen in exp_07 (stopped at epoch 7).

Architecture:
    Shared layer:
        shared_item_emb: Embedding(num_movies+1, 32)  ← used by both towers

    User tower:
        user_id  → Embedding(32) → Flatten
        hist_ids → shared_item_emb → MaskedMeanPool → Dense(32) → BN
        concat   → MLP(64,32) → L2-norm

    Item tower:
        text_emb(384) → Dense(64, relu) → BN        (text branch)
        movie_id      → shared_item_emb → Flatten   (shared ID bridge)
        concat(96)    → Dense(64, relu) → Dense(32) → L2-norm
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import tensorflow as tf
import keras
from keras import layers

from src.data.loader import DataBundle
from src.experiments.base import BaseExperiment, ExperimentConfig
from src.layers.pooling import MaskedMeanPool
from src.models.base import BaseTwoTowerModel

CONFIG = ExperimentConfig(
    exp_id="08",
    name="Shared Item Emb + Longer Training",
    with_history=True,
    with_text_embs=True,
    # Longer training
    epochs=50,
    patience=10,
    learning_rate=5e-4,
)


def _build_towers(num_users: int, num_movies: int, pad_idx: int,
                  embedding_dim: int, hist_proj_dim: int,
                  tower_units: tuple, dropout_rate: float,
                  max_hist_len: int, text_emb_dim: int,
                  item_proj_dims: tuple) -> tuple[keras.Model, keras.Model]:
    """Build user and item towers sharing a single item embedding layer."""

    # Shared item embedding — used in both towers
    shared_item_emb = layers.Embedding(
        num_movies + 1, embedding_dim, name="shared_item_emb"
    )

    # ---- User tower ----
    uid_inp = keras.Input(shape=(1,), dtype=tf.int32, name="user_id")
    hist_inp = keras.Input(shape=(max_hist_len,), dtype=tf.int32, name="hist_ids")

    uid_emb = layers.Embedding(num_users, embedding_dim, name="user_emb")(uid_inp)
    uid_emb = layers.Flatten(name="user_emb_flat")(uid_emb)

    hist_emb = shared_item_emb(hist_inp)
    hist_vec = MaskedMeanPool(pad_idx=pad_idx, name="hist_pool")(hist_emb, hist_inp)
    hist_vec = layers.Dense(hist_proj_dim, activation="relu", name="hist_proj")(hist_vec)
    hist_vec = layers.BatchNormalization(name="hist_bn")(hist_vec)

    x = layers.Concatenate(name="user_concat")([uid_emb, hist_vec])
    for i, units in enumerate(tower_units):
        x = layers.Dense(units, activation="relu", name=f"user_dense_{i}")(x)
        x = layers.Dropout(dropout_rate, name=f"user_drop_{i}")(x)
    x = layers.Dense(embedding_dim, name="user_out")(x)
    x = layers.UnitNormalization(axis=-1, name="user_vec")(x)
    user_tower = keras.Model([uid_inp, hist_inp], x, name="user_tower")

    # ---- Item tower ----
    emb_inp = keras.Input(shape=(text_emb_dim,), dtype=tf.float32, name="item_text_emb")
    id_inp = keras.Input(shape=(1,), dtype=tf.int32, name="item_id")

    # Text branch
    text_x = emb_inp
    for i, units in enumerate(item_proj_dims):
        text_x = layers.Dense(units, activation="relu", name=f"item_proj_{i}")(text_x)
        text_x = layers.BatchNormalization(name=f"item_bn_{i}")(text_x)
        text_x = layers.Dropout(dropout_rate, name=f"item_drop_{i}")(text_x)

    # Shared ID bridge
    id_emb = shared_item_emb(id_inp)
    id_emb = layers.Flatten(name="item_id_flat")(id_emb)

    # Fuse text + ID
    x = layers.Concatenate(name="item_concat")([text_x, id_emb])
    x = layers.Dense(64, activation="relu", name="item_fuse_0")(x)
    x = layers.Dropout(dropout_rate, name="item_fuse_drop_0")(x)
    x = layers.Dense(embedding_dim, name="item_out")(x)
    x = layers.UnitNormalization(axis=-1, name="item_vec")(x)
    item_tower = keras.Model([emb_inp, id_inp], x, name="item_tower")

    return user_tower, item_tower


class TwoTowerModel(BaseTwoTowerModel):
    def call(self, inputs, training=False):
        user_ids, hist_ids, item_text_embs, item_ids = inputs
        user_vec = self.user_tower([user_ids, hist_ids], training=training)
        item_vec = self.item_tower([item_text_embs, item_ids], training=training)
        return tf.matmul(user_vec, item_vec, transpose_b=True) / self.temperature


def _make_dataset(df: pd.DataFrame, bundle: DataBundle, config: ExperimentConfig,
                  shuffle: bool, random_seed: int) -> tf.data.Dataset:
    user_ids = df["user_idx"].values.astype(np.int32)
    item_ids = df["movie_idx"].values.astype(np.int32)
    hist_ids = bundle.user_history[user_ids].astype(np.int32)
    labels = np.zeros(len(df), dtype=np.float32)

    emb_table = tf.constant(bundle.item_text_embs_padded, dtype=tf.float32)

    base_ds = tf.data.Dataset.from_tensor_slices(
        ((user_ids, hist_ids, item_ids), labels)
    )
    if shuffle:
        base_ds = base_ds.shuffle(buffer_size=len(df), seed=random_seed)

    def lookup_item_emb(inputs, label):
        uid, hids, iid = inputs
        item_emb = tf.gather(emb_table, iid)
        return (uid, hids, item_emb, iid), label

    return (
        base_ds
        .batch(config.batch_size)
        .map(lookup_item_emb, num_parallel_calls=tf.data.AUTOTUNE)
        .prefetch(tf.data.AUTOTUNE)
    )


class Experiment(BaseExperiment):
    config = CONFIG

    def build_model(self, bundle: DataBundle):
        user_tower, item_tower = _build_towers(
            num_users=bundle.num_users,
            num_movies=bundle.num_movies,
            pad_idx=bundle.pad_idx,
            embedding_dim=self.config.embedding_dim,
            hist_proj_dim=self.config.hist_proj_dim,
            tower_units=self.config.tower_units,
            dropout_rate=self.config.dropout_rate,
            max_hist_len=self.config.max_hist_len,
            text_emb_dim=bundle.item_text_embs.shape[1],
            item_proj_dims=self.config.item_proj_dims,
        )
        model = TwoTowerModel(user_tower, item_tower, self.config.temperature)
        model.compile(optimizer=keras.optimizers.Adam(self.config.learning_rate))
        return model, user_tower, item_tower

    def get_dataset(self, df: pd.DataFrame, bundle: DataBundle, shuffle: bool):
        return _make_dataset(df, bundle, self.config, shuffle, self.config.random_seed)

    def get_item_inputs(self, bundle: DataBundle):
        return [bundle.item_text_embs, np.arange(bundle.num_movies, dtype=np.int32)]

    def get_user_inputs(self, user_ids: np.ndarray, bundle: DataBundle):
        return [user_ids, bundle.user_history[user_ids]]
