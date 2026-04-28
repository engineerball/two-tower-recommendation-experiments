"""Transformer-based history encoder layers."""

from __future__ import annotations

import keras
from keras import layers
import tensorflow as tf


class TransformerBlock(keras.Layer):
    """
    Pre-norm Transformer block: LayerNorm → MHA → residual → LayerNorm → FFN → residual.

    All constructor args are JSON-serializable primitives for model.save() compatibility.

    Args:
        d_model: Input/output dimension.
        num_heads: Number of attention heads (must evenly divide d_model).
        ff_dim: Feed-forward inner dimension.
        dropout_rate: Dropout rate applied after attention and FFN.
    """

    def __init__(self, d_model: int, num_heads: int, ff_dim: int,
                 dropout_rate: float, **kwargs):
        super().__init__(**kwargs)
        self.d_model = d_model
        self.num_heads = num_heads
        self.ff_dim = ff_dim
        self.dropout_rate = dropout_rate

        self.attn = layers.MultiHeadAttention(
            num_heads=num_heads,
            key_dim=d_model // num_heads,
            dropout=dropout_rate,
        )
        self.ffn = keras.Sequential([
            layers.Dense(ff_dim, activation="relu"),
            layers.Dense(d_model),
        ], name="ffn")
        self.norm1 = layers.LayerNormalization(epsilon=1e-6)
        self.norm2 = layers.LayerNormalization(epsilon=1e-6)
        self.drop1 = layers.Dropout(dropout_rate)
        self.drop2 = layers.Dropout(dropout_rate)

    def call(self, x, attention_mask=None, training=False):
        normed = self.norm1(x)
        attn_out = self.attn(
            normed, normed,
            attention_mask=attention_mask,
            training=training,
        )
        x = x + self.drop1(attn_out, training=training)

        normed = self.norm2(x)
        ffn_out = self.ffn(normed)
        x = x + self.drop2(ffn_out, training=training)
        return x

    def get_config(self):
        config = super().get_config()
        config.update({
            "d_model": self.d_model,
            "num_heads": self.num_heads,
            "ff_dim": self.ff_dim,
            "dropout_rate": self.dropout_rate,
        })
        return config


class TransformerHistoryEncoder(keras.Layer):
    """
    Encodes a padded sequence of item IDs using a Transformer + masked mean-pool.

    All constructor args are JSON-serializable primitives for model.save() compatibility.
    PAD positions are clamped to index 0 before embedding lookup; the padding mask ensures
    their contribution to the final mean-pool is zero.

    Args:
        num_movies: Vocabulary size (NOT +1; PAD positions are clamped to 0).
        embedding_dim: Item embedding dimension.
        max_len: MAX_HIST_LEN.
        pad_idx: PAD_IDX (= num_movies).
        num_heads: MHA heads.
        ff_dim: FFN inner size.
        num_layers: Number of stacked Transformer blocks.
        dropout_rate: Dropout rate used throughout.

    Input: (B, L) int32 — padded history IDs
    Output: (B, D) float32 — aggregated sequence representation
    """

    def __init__(self, num_movies: int, embedding_dim: int, max_len: int,
                 pad_idx: int, num_heads: int, ff_dim: int, num_layers: int,
                 dropout_rate: float, **kwargs):
        super().__init__(**kwargs)
        self.num_movies = num_movies
        self.embedding_dim = embedding_dim
        self.max_len = max_len
        self.pad_idx = pad_idx
        self.num_heads = num_heads
        self.ff_dim = ff_dim
        self.num_layers = num_layers
        self.dropout_rate = dropout_rate

        self.embedding = layers.Embedding(num_movies, embedding_dim, name="hist_item_emb")
        self.pos_emb = layers.Embedding(max_len, embedding_dim, name="hist_pos_emb")
        self.transformer_blocks = [
            TransformerBlock(embedding_dim, num_heads, ff_dim,
                             dropout_rate, name=f"transformer_{i}")
            for i in range(num_layers)
        ]
        self.dropout = layers.Dropout(dropout_rate)

    def call(self, hist_ids, training=False):
        # Clamp PAD_IDX to 0 — out-of-range for Embedding(num_movies)
        safe_ids = tf.where(
            tf.equal(hist_ids, self.pad_idx),
            tf.zeros_like(hist_ids),
            hist_ids,
        )  # (B, L)

        positions = tf.range(tf.shape(hist_ids)[1])[tf.newaxis, :]  # (1, L)
        x = self.embedding(safe_ids) + self.pos_emb(positions)       # (B, L, D)
        x = self.dropout(x, training=training)

        # Attention mask: (B, 1, L) — True = valid position
        valid_mask = tf.not_equal(hist_ids, self.pad_idx)            # (B, L)
        attn_mask = valid_mask[:, tf.newaxis, :]                     # (B, 1, L)

        for block in self.transformer_blocks:
            x = block(x, attention_mask=attn_mask, training=training)

        # Masked mean-pool (ignore PAD positions)
        valid_f = tf.cast(valid_mask, tf.float32)[:, :, tf.newaxis]  # (B, L, 1)
        summed = tf.reduce_sum(x * valid_f, axis=1)                  # (B, D)
        count = tf.reduce_sum(tf.cast(valid_mask, tf.float32),
                              axis=1, keepdims=True) + 1e-8           # (B, 1)
        return summed / count                                          # (B, D)

    def get_config(self):
        config = super().get_config()
        config.update({
            "num_movies": self.num_movies,
            "embedding_dim": self.embedding_dim,
            "max_len": self.max_len,
            "pad_idx": self.pad_idx,
            "num_heads": self.num_heads,
            "ff_dim": self.ff_dim,
            "num_layers": self.num_layers,
            "dropout_rate": self.dropout_rate,
        })
        return config
