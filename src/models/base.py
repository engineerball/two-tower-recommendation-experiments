"""Base Two-Tower model with shared training step logic."""

from __future__ import annotations

import keras
import tensorflow as tf


class BaseTwoTowerModel(keras.Model):
    """
    Abstract base for all Two-Tower experiments.

    Provides shared train_step / test_step with in-batch softmax loss.
    Subclasses must implement call() to define how their specific inputs
    are routed to user_tower and item_tower.

    Note: We save user_tower and item_tower individually, not TwoTowerModel,
    so serialization of BaseTwoTowerModel itself is not required.
    """

    def __init__(self, user_tower: keras.Model, item_tower: keras.Model,
                 temperature: float = 0.07):
        super().__init__()
        self.user_tower = user_tower
        self.item_tower = item_tower
        self.temperature = temperature

    def call(self, inputs, training=False):
        raise NotImplementedError("Subclasses must implement call()")

    def _step(self, data, training: bool):
        inputs, _ = data
        # Get batch size from the first tensor in the input structure
        first_tensor = tf.nest.flatten(inputs)[0]
        batch_size = tf.shape(first_tensor)[0]
        labels = tf.range(batch_size)

        logits = self(inputs, training=training)
        loss = tf.reduce_mean(
            tf.nn.sparse_softmax_cross_entropy_with_logits(
                labels=labels, logits=logits
            )
        )
        top1_acc = tf.reduce_mean(
            tf.cast(
                tf.equal(tf.argmax(logits, axis=1, output_type=tf.int32), labels),
                tf.float32,
            )
        )
        return loss, top1_acc

    def train_step(self, data):
        with tf.GradientTape() as tape:
            loss, top1_acc = self._step(data, training=True)
        self.optimizer.apply_gradients(
            zip(tape.gradient(loss, self.trainable_variables), self.trainable_variables)
        )
        return {"loss": loss, "top1_acc": top1_acc}

    def test_step(self, data):
        loss, top1_acc = self._step(data, training=False)
        return {"loss": loss, "top1_acc": top1_acc}
