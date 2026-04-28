"""
Experiment 11: DCN-v2 Cross Network User Tower.

Builds on exp_10 by replacing the simple MLP fusion in the User Tower with a 
DCN-v2 (Deep & Cross Network) architecture. 

Why DCN-v2:
In exp_10, we concatenated User ID, History ID, and History Content. DCN-v2 is 
designed to explicitly capture feature interactions (crosses) which is often 
more effective than leaving it to a standard MLP, especially when combining 
sparse IDs and dense embeddings.

Architecture:
    User tower:
        Input: [user_id, hist_id_vec, hist_txt_vec] (concat into x0)
        Cross Network: x_{l+1} = x_0 * (W_l * x_l + b_l) + x_l
        Deep Network: Standard MLP (Dense layers)
        Combine: Concat(Cross_out, Deep_out) -> Final projection

    Item tower (same as exp_09/10):
        [text_emb(384)] -> SE-Gate(384) -> Dense(64)
        [movie_id] -> Embedding(32)
        concat -> Dense(64) -> Dense(32) -> L2-norm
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
    exp_id="11",
    name="DCN-v2 User Tower",
    with_history=True,
    with_text_embs=True,
    tower_units=(128, 64),
)

class CrossNetwork(layers.Layer):
    """
    DCN-v2 Cross Network layer.
    Computes x_{l+1} = x_0 * (W_l * x_l + b_l) + x_l
    """
    def __init__(self, num_layers: int = 2, name="cross_network"):
        super().__init__(name=name)
        self.num_layers = num_layers

    def build(self, input_shape):
        d = input_shape[-1]
        self.kernels = [
            self.add_weight(name=f"kernel_{i}", shape=(d, 1), initializer="glorot_uniform")
            for i in range(self.num_layers)
        ]
        self.biases = [
            self.add_weight(name=f"bias_{i}", shape=(d,), initializer="zeros")
            for i in range(self.num_layers)
        ]
        super().build(input_shape)

    def call(self, x0):
        xl = x0
        for i in range(self.num_layers):
            # W * xl
            prod = tf.matmul(xl, self.kernels[i])  # (batch, 1)
            # x0 * (W * xl + b) + xl
            xl = x0 * (prod + self.biases[i]) + xl
        return xl

def _build_user_tower(num_users: int, num_movies: int, pad_idx: int,
                      embedding_dim: int, hist_proj_dim: int,
                      text_emb_dim: int,
                      tower_units: tuple, dropout_rate: float,
                      max_hist_len: int) -> keras.Model:
    uid_inp = keras.Input(shape=(1,), dtype=tf.int32, name="user_id")
    hist_id_inp = keras.Input(shape=(max_hist_len,), dtype=tf.int32, name="hist_ids")
    hist_txt_inp = keras.Input(shape=(max_hist_len, text_emb_dim), dtype=tf.float32, name="hist_text_embs")

    # 1. User ID branch
    uid_emb = layers.Embedding(num_users, embedding_dim, name="user_emb")(uid_inp)
    uid_emb = layers.Flatten(name="user_emb_flat")(uid_emb)

    # 2. History ID branch
    hist_id_emb = layers.Embedding(
        num_movies + 1, embedding_dim, mask_zero=False, name="hist_item_emb"
    )(hist_id_inp)
    hist_id_vec = MaskedMeanPool(pad_idx=pad_idx, name="hist_id_pool")(hist_id_emb, hist_id_inp)
    hist_id_vec = layers.Dense(hist_proj_dim, activation="relu", name="hist_id_proj")(hist_id_vec)
    hist_id_vec = layers.BatchNormalization(name="hist_id_bn")(hist_id_vec)

    # 3. History Content branch
    hist_txt_vec = MaskedMeanPool(pad_idx=pad_idx, name="hist_txt_pool")(hist_txt_inp, hist_id_inp)
    se_gate = layers.Dense(text_emb_dim, activation="sigmoid", name="user_se_gate")(hist_txt_vec)
    hist_txt_gated = layers.Multiply(name="user_se_gated")([hist_txt_vec, se_gate])
    hist_txt_vec = layers.Dense(64, activation="relu", name="hist_txt_proj")(hist_txt_gated)
    hist_txt_vec = layers.BatchNormalization(name="hist_txt_bn")(hist_txt_vec)

    # 4. Concatenate initial features (x0)
    x0 = layers.Concatenate(name="user_concat_x0")([uid_emb, hist_id_vec, hist_txt_vec])
    
    # 5. DCN-v2 Cross Network
    cross_out = CrossNetwork(num_layers=2, name="cross_net")(x0)
    
    # 6. Deep Network (MLP)
    deep_out = x0
    for i, units in enumerate(tower_units):
        deep_out = layers.Dense(units, activation="relu", name=f"user_deep_{i}")(deep_out)
        deep_out = layers.Dropout(dropout_rate, name=f"user_drop_{i}")(deep_out)
        
    # 7. Final Fusion
    x = layers.Concatenate(name="user_final_concat")([cross_out, deep_out])
    x = layers.Dense(embedding_dim, name="user_out")(x)
    x = layers.UnitNormalization(axis=-1, name="user_vec")(x)
    
    return keras.Model([uid_inp, hist_id_inp, hist_txt_inp], x, name="user_tower")


def _build_item_tower(num_movies: int, text_emb_dim: int, proj_dims: tuple,
                      embedding_dim: int, dropout_rate: float) -> keras.Model:
    """Same as exp_09/10."""
    emb_inp = keras.Input(shape=(text_emb_dim,), dtype=tf.float32, name="item_text_emb")
    id_inp = keras.Input(shape=(1,), dtype=tf.int32, name="item_id")

    # Light-SE gate
    se_gate = layers.Dense(text_emb_dim, activation="sigmoid", name="item_se_gate")(emb_inp)
    gated = layers.Multiply(name="item_se_gated")([emb_inp, se_gate])

    text_x = gated
    for i, units in enumerate(proj_dims):
        text_x = layers.Dense(units, activation="relu", name=f"item_proj_{i}")(text_x)
        text_x = layers.BatchNormalization(name=f"item_bn_{i}")(text_x)
        text_x = layers.Dropout(dropout_rate, name=f"item_drop_{i}")(text_x)

    id_emb = layers.Embedding(num_movies, embedding_dim, name="item_id_emb")(id_inp)
    id_emb = layers.Flatten(name="item_id_flat")(id_emb)

    x = layers.Concatenate(name="item_concat")([text_x, id_emb])
    x = layers.Dense(64, activation="relu", name="item_fuse_0")(x)
    x = layers.Dropout(dropout_rate, name="item_fuse_drop_0")(x)
    x = layers.Dense(embedding_dim, name="item_out")(x)
    x = layers.UnitNormalization(axis=-1, name="item_vec")(x)
    return keras.Model([emb_inp, id_inp], x, name="item_tower")


class TwoTowerModel(BaseTwoTowerModel):
    def call(self, inputs, training=False):
        user_ids, hist_ids, hist_txt_embs, item_text_embs, item_ids = inputs
        user_vec = self.user_tower([user_ids, hist_ids, hist_txt_embs], training=training)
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

    def lookup_embs(inputs, label):
        uid, hids, iid = inputs
        item_emb = tf.gather(emb_table, iid)
        hist_txt_emb = tf.gather(emb_table, hids)
        return (uid, hids, hist_txt_emb, item_emb, iid), label

    return (
        base_ds
        .batch(config.batch_size)
        .map(lookup_embs, num_parallel_calls=tf.data.AUTOTUNE)
        .prefetch(tf.data.AUTOTUNE)
    )


class Experiment(BaseExperiment):
    config = CONFIG

    def build_model(self, bundle: DataBundle):
        user_tower = _build_user_tower(
            bundle.num_users, bundle.num_movies, bundle.pad_idx,
            self.config.embedding_dim, self.config.hist_proj_dim,
            bundle.item_text_embs.shape[1],
            self.config.tower_units, self.config.dropout_rate,
            self.config.max_hist_len,
        )
        item_tower = _build_item_tower(
            bundle.num_movies, bundle.item_text_embs.shape[1],
            self.config.item_proj_dims, self.config.embedding_dim,
            self.config.dropout_rate,
        )
        model = TwoTowerModel(user_tower, item_tower, self.config.temperature)
        model.compile(optimizer=keras.optimizers.Adam(self.config.learning_rate))
        return model, user_tower, item_tower

    def get_dataset(self, df: pd.DataFrame, bundle: DataBundle, shuffle: bool):
        return _make_dataset(df, bundle, self.config, shuffle, self.config.random_seed)

    def get_item_inputs(self, bundle: DataBundle):
        return [bundle.item_text_embs, np.arange(bundle.num_movies, dtype=np.int32)]

    def get_user_inputs(self, user_ids: np.ndarray, bundle: DataBundle):
        hist_ids = bundle.user_history[user_ids]
        hist_txt_embs = bundle.item_text_embs_padded[hist_ids]
        return [user_ids, hist_ids, hist_txt_embs]
