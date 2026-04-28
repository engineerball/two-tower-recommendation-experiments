"""Custom Keras pooling layers."""

from __future__ import annotations

import keras
import tensorflow as tf


class MaskedMeanPool(keras.Layer):
    """
    Mean-pools a sequence of embeddings, ignoring PAD positions.

    Input:
        embeddings: (B, L, D)
        hist_ids:   (B, L) int32 — used to create the mask

    Output: (B, D)
    """

    def __init__(self, pad_idx: int, **kwargs):
        super().__init__(**kwargs)
        self.pad_idx = pad_idx

    def call(self, embeddings, hist_ids):
        mask = tf.cast(tf.not_equal(hist_ids, self.pad_idx), tf.float32)  # (B, L)
        mask3d = tf.expand_dims(mask, -1)                                  # (B, L, 1)
        summed = tf.reduce_sum(embeddings * mask3d, axis=1)                # (B, D)
        count = tf.reduce_sum(mask, axis=1, keepdims=True) + 1e-8          # (B, 1)
        return summed / count                                               # (B, D)

    def get_config(self):
        return {**super().get_config(), "pad_idx": self.pad_idx}
