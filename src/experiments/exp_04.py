"""Experiment 04: Transformer history encoder + genre item tower."""

from __future__ import annotations

import numpy as np
import pandas as pd
import tensorflow as tf
import keras
from keras import layers

from src.data.loader import DataBundle
from src.experiments.base import BaseExperiment, ExperimentConfig
from src.layers.transformer import TransformerHistoryEncoder
from src.models.base import BaseTwoTowerModel

CONFIG = ExperimentConfig(
    exp_id="04",
    name="Transformer History",
    with_genres=True,
    with_history=True,
)


def _build_user_tower(num_users: int, num_movies: int, pad_idx: int,
                      embedding_dim: int, max_hist_len: int,
                      num_heads: int, ff_dim: int, num_transformer_layers: int,
                      tower_units: tuple, dropout_rate: float) -> keras.Model:
    """User tower: ID embed + TransformerHistoryEncoder → concat → MLP → L2."""
    uid_inp = keras.Input(shape=(1,), dtype=tf.int32, name="user_id")
    hist_inp = keras.Input(shape=(max_hist_len,), dtype=tf.int32, name="hist_ids")

    uid_emb = layers.Embedding(num_users, embedding_dim, name="user_emb")(uid_inp)
    uid_emb = layers.Flatten()(uid_emb)

    hist_enc = TransformerHistoryEncoder(
        num_movies=num_movies,
        embedding_dim=embedding_dim,
        max_len=max_hist_len,
        pad_idx=pad_idx,
        num_heads=num_heads,
        ff_dim=ff_dim,
        num_layers=num_transformer_layers,
        dropout_rate=dropout_rate,
        name="transformer_history_encoder",
    )
    hist_vec = hist_enc(hist_inp)
    hist_vec = layers.LayerNormalization(name="hist_out_norm")(hist_vec)

    x = layers.Concatenate(name="user_concat")([uid_emb, hist_vec])
    for i, units in enumerate(tower_units):
        x = layers.Dense(units, activation="relu", name=f"user_dense_{i}")(x)
        x = layers.Dropout(dropout_rate, name=f"user_drop_{i}")(x)
    x = layers.Dense(embedding_dim, name="user_proj")(x)
    x = layers.UnitNormalization(axis=-1, name="user_vec")(x)
    return keras.Model([uid_inp, hist_inp], x, name="user_tower")


def _build_item_tower(num_movies: int, num_genres: int, embedding_dim: int,
                      genre_proj_dim: int, tower_units: tuple,
                      dropout_rate: float) -> keras.Model:
    """Item tower: ID embed + genre multi-hot → concat → MLP → L2 (same as exp_03)."""
    id_inp = keras.Input(shape=(1,), dtype=tf.int32, name="item_id")
    gv_inp = keras.Input(shape=(num_genres,), dtype=tf.float32, name="genre_vec")

    id_emb = layers.Embedding(num_movies, embedding_dim, name="item_emb")(id_inp)
    id_emb = layers.Flatten()(id_emb)

    gv = layers.Dense(genre_proj_dim, activation="relu", name="genre_proj")(gv_inp)
    gv = layers.BatchNormalization(name="genre_bn")(gv)

    x = layers.Concatenate(name="item_concat")([id_emb, gv])
    for i, units in enumerate(tower_units):
        x = layers.Dense(units, activation="relu", name=f"item_dense_{i}")(x)
        x = layers.Dropout(dropout_rate, name=f"item_drop_{i}")(x)
    x = layers.Dense(embedding_dim, name="item_out")(x)
    x = layers.UnitNormalization(axis=-1, name="item_vec")(x)
    return keras.Model([id_inp, gv_inp], x, name="item_tower")


class TwoTowerModel(BaseTwoTowerModel):
    def call(self, inputs, training=False):
        user_ids, hist_ids, item_ids, genre_vecs = inputs
        user_vec = self.user_tower([user_ids, hist_ids], training=training)
        item_vec = self.item_tower([item_ids, genre_vecs], training=training)
        return tf.matmul(user_vec, item_vec, transpose_b=True) / self.temperature


def _make_dataset(df: pd.DataFrame, bundle: DataBundle, config: ExperimentConfig,
                  shuffle: bool, random_seed: int) -> tf.data.Dataset:
    user_ids = df["user_idx"].values.astype(np.int32)
    item_ids = df["movie_idx"].values.astype(np.int32)
    hist_ids = bundle.user_history[user_ids]
    genre_vecs = bundle.genre_matrix[item_ids]
    labels = np.zeros(len(df), dtype=np.float32)
    ds = tf.data.Dataset.from_tensor_slices(
        ((user_ids, hist_ids, item_ids, genre_vecs), labels)
    )
    if shuffle:
        ds = ds.shuffle(buffer_size=len(df), seed=random_seed)
    return ds.batch(config.batch_size).prefetch(tf.data.AUTOTUNE)


class Experiment(BaseExperiment):
    config = CONFIG

    def build_model(self, bundle: DataBundle):
        user_tower = _build_user_tower(
            bundle.num_users, bundle.num_movies, bundle.pad_idx,
            self.config.embedding_dim, self.config.max_hist_len,
            self.config.num_transformer_heads, self.config.transformer_ff_dim,
            self.config.num_transformer_layers,
            self.config.tower_units, self.config.dropout_rate,
        )
        item_tower = _build_item_tower(
            bundle.num_movies, bundle.num_genres, self.config.embedding_dim,
            self.config.genre_proj_dim, self.config.tower_units, self.config.dropout_rate,
        )

        # Sync item embedding weights into the transformer encoder for warm-start
        item_emb_layer = item_tower.get_layer("item_emb")
        hist_enc_layer = user_tower.get_layer("transformer_history_encoder")
        hist_enc_layer.embedding.set_weights(item_emb_layer.get_weights())
        print("Transformer history encoder embedding initialized from item tower weights.")

        model = TwoTowerModel(user_tower, item_tower, self.config.temperature)
        model.compile(optimizer=keras.optimizers.Adam(self.config.learning_rate))
        return model, user_tower, item_tower

    def get_dataset(self, df: pd.DataFrame, bundle: DataBundle, shuffle: bool):
        return _make_dataset(df, bundle, self.config, shuffle, self.config.random_seed)

    def get_item_inputs(self, bundle: DataBundle):
        return [np.arange(bundle.num_movies, dtype=np.int32), bundle.genre_matrix]

    def get_user_inputs(self, user_ids: np.ndarray, bundle: DataBundle):
        return [user_ids, bundle.user_history[user_ids]]
