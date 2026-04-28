"""Experiment 05: Pretrained text embeddings for items; text mean-pool for user history."""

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
    exp_id="05",
    name="Pretrained Text Emb",
    with_history=True,
    with_text_embs=True,
    hist_proj_dim=64,
    tower_units=(64, 32),
)


def _build_item_tower(text_emb_dim: int, proj_dims: tuple, embedding_dim: int,
                      dropout_rate: float) -> keras.Model:
    """Item tower: frozen text emb (384) → projection MLP → L2-norm."""
    emb_inp = keras.Input(shape=(text_emb_dim,), dtype=tf.float32, name="item_text_emb")
    x = emb_inp
    for i, units in enumerate(proj_dims):
        x = layers.Dense(units, activation="relu", name=f"item_proj_{i}")(x)
        x = layers.BatchNormalization(name=f"item_bn_{i}")(x)
        x = layers.Dropout(dropout_rate, name=f"item_drop_{i}")(x)
    x = layers.Dense(embedding_dim, name="item_out")(x)
    x = layers.UnitNormalization(axis=-1, name="item_vec")(x)
    return keras.Model(emb_inp, x, name="item_tower")


def _build_user_tower(num_users: int, text_emb_dim: int, max_hist_len: int,
                      hist_proj_dim: int, tower_units: tuple, embedding_dim: int,
                      dropout_rate: float) -> keras.Model:
    """
    User tower:
      user_id   → Embedding(32) → flatten
      hist_embs → MaskedMeanPool (via hist_mask) → Dense(64) → BN
      concat    → MLP → L2-norm
    """
    uid_inp = keras.Input(shape=(1,), dtype=tf.int32, name="user_id")
    hemb_inp = keras.Input(shape=(max_hist_len, text_emb_dim), dtype=tf.float32, name="hist_embs")
    hmask_inp = keras.Input(shape=(max_hist_len,), dtype=tf.float32, name="hist_mask")

    uid_emb = layers.Embedding(num_users, embedding_dim, name="user_emb")(uid_inp)
    uid_emb = layers.Flatten(name="user_emb_flat")(uid_emb)

    # Masked mean-pool over text history embeddings
    mask3d = layers.Reshape((max_hist_len, 1), name="mask_reshape")(hmask_inp)
    masked = layers.Multiply(name="apply_mask")([hemb_inp, mask3d])
    summed = layers.Lambda(lambda t: tf.reduce_sum(t, axis=1), name="hist_sum")(masked)
    count = layers.Lambda(
        lambda m: tf.reduce_sum(m, axis=1, keepdims=True) + 1e-8,
        name="hist_count"
    )(hmask_inp)
    hist_vec = layers.Lambda(lambda t: t[0] / t[1], name="hist_mean")([summed, count])
    hist_vec = layers.Dense(hist_proj_dim, activation="relu", name="hist_proj")(hist_vec)
    hist_vec = layers.BatchNormalization(name="hist_bn")(hist_vec)

    x = layers.Concatenate(name="user_concat")([uid_emb, hist_vec])
    for i, units in enumerate(tower_units):
        x = layers.Dense(units, activation="relu", name=f"user_dense_{i}")(x)
        x = layers.Dropout(dropout_rate, name=f"user_drop_{i}")(x)
    x = layers.Dense(embedding_dim, name="user_out")(x)
    x = layers.UnitNormalization(axis=-1, name="user_vec")(x)
    return keras.Model([uid_inp, hemb_inp, hmask_inp], x, name="user_tower")


class TwoTowerModel(BaseTwoTowerModel):
    def call(self, inputs, training=False):
        user_ids, hist_embs, hist_mask, item_embs = inputs
        user_vec = self.user_tower([user_ids, hist_embs, hist_mask], training=training)
        item_vec = self.item_tower(item_embs, training=training)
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

    def lookup_embeddings(inputs, label):
        uid, hids, iid = inputs
        item_emb = tf.gather(emb_table, iid)
        hist_embs = tf.gather(emb_table, hids)
        hist_mask = tf.cast(tf.not_equal(hids, bundle.pad_idx), tf.float32)
        return (uid, hist_embs, hist_mask, item_emb), label

    return (
        base_ds
        .batch(config.batch_size)
        .map(lookup_embeddings, num_parallel_calls=tf.data.AUTOTUNE)
        .prefetch(tf.data.AUTOTUNE)
    )


class Experiment(BaseExperiment):
    config = CONFIG

    def build_model(self, bundle: DataBundle):
        item_tower = _build_item_tower(
            bundle.item_text_embs.shape[1], self.config.item_proj_dims,
            self.config.embedding_dim, self.config.dropout_rate,
        )
        user_tower = _build_user_tower(
            bundle.num_users, bundle.item_text_embs.shape[1], self.config.max_hist_len,
            self.config.hist_proj_dim, self.config.tower_units,
            self.config.embedding_dim, self.config.dropout_rate,
        )
        model = TwoTowerModel(user_tower, item_tower, self.config.temperature)
        model.compile(optimizer=keras.optimizers.Adam(self.config.learning_rate))
        return model, user_tower, item_tower

    def get_dataset(self, df: pd.DataFrame, bundle: DataBundle, shuffle: bool):
        return _make_dataset(df, bundle, self.config, shuffle, self.config.random_seed)

    def get_item_inputs(self, bundle: DataBundle):
        return bundle.item_text_embs

    def get_user_inputs(self, user_ids: np.ndarray, bundle: DataBundle):
        hist_ids = bundle.user_history[user_ids]
        hist_embs = bundle.item_text_embs_padded[hist_ids]
        hist_mask = (hist_ids != bundle.pad_idx).astype(np.float32)
        return [user_ids, hist_embs, hist_mask]
