"""Ranking evaluation metrics: Recall@K and NDCG@K."""

from __future__ import annotations

from typing import Callable, Sequence

import numpy as np
import pandas as pd


def dcg_at_k(ranked_items: np.ndarray, positives: set, k: int) -> float:
    return sum(
        1.0 / np.log2(rank + 2)
        for rank, item in enumerate(ranked_items[:k])
        if item in positives
    )


def ndcg_at_k(ranked_items: np.ndarray, positives: set, k: int) -> float:
    actual = dcg_at_k(ranked_items, positives, k)
    ideal = sum(1.0 / np.log2(r + 2) for r in range(min(len(positives), k)))
    return actual / ideal if ideal > 0 else 0.0


def recall_at_k(ranked_items: np.ndarray, positives: set, k: int) -> float:
    return len(set(ranked_items[:k]) & positives) / len(positives) if positives else 0.0


def evaluate_ranking(
    user_tower,
    item_tower,
    test_df: pd.DataFrame,
    get_item_inputs_fn: Callable,
    get_user_inputs_fn: Callable,
    ks: Sequence[int] = (5, 10, 20),
    item_batch_size: int = 512,
    user_batch_size: int = 256,
) -> dict:
    """
    Compute Recall@K and NDCG@K for all users in test_df.

    Args:
        user_tower: Keras model producing user embeddings.
        item_tower: Keras model producing item embeddings.
        test_df: DataFrame with columns user_idx, movie_idx.
        get_item_inputs_fn: Callable() → inputs for item_tower.predict().
        get_user_inputs_fn: Callable(user_ids_arr) → inputs for user_tower.predict().
        ks: Cutoff values for metrics.
        item_batch_size: Batch size for item tower prediction.
        user_batch_size: Batch size for user tower prediction.

    Returns:
        Dict mapping "Recall@K" / "NDCG@K" → mean float across test users.
    """
    # Pre-compute all item embeddings
    item_inputs = get_item_inputs_fn()
    all_item_vecs = item_tower.predict(item_inputs, batch_size=item_batch_size, verbose=0)  # (M, D)

    # Ground-truth positives per user
    user_positives = test_df.groupby("user_idx")["movie_idx"].apply(set).to_dict()
    unique_users = sorted(user_positives.keys())

    # Batch-compute user embeddings
    user_ids_arr = np.array(unique_users, dtype=np.int32)
    user_inputs = get_user_inputs_fn(user_ids_arr)
    user_vecs = user_tower.predict(user_inputs, batch_size=user_batch_size, verbose=0)  # (U, D)

    score_matrix = user_vecs @ all_item_vecs.T  # (U, M)

    max_k = max(ks)
    accum: dict[str, list[float]] = {f"Recall@{k}": [] for k in ks}
    accum.update({f"NDCG@{k}": [] for k in ks})

    for i, uid in enumerate(unique_users):
        ranked = np.argsort(-score_matrix[i])[:max_k]
        positives = user_positives[uid]
        for k in ks:
            accum[f"Recall@{k}"].append(recall_at_k(ranked, positives, k))
            accum[f"NDCG@{k}"].append(ndcg_at_k(ranked, positives, k))

    return {metric: float(np.mean(vals)) for metric, vals in accum.items()}
