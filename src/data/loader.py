"""MovieLens Small data loading, preprocessing, and feature engineering."""

from __future__ import annotations

import os
import zipfile
import requests
import time
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder, MultiLabelBinarizer

MOVIELENS_URL = "https://files.grouplens.org/datasets/movielens/ml-latest-small.zip"


@dataclass
class DataBundle:
    train_df: pd.DataFrame
    val_df: pd.DataFrame
    test_df: pd.DataFrame
    num_users: int
    num_movies: int
    pad_idx: int
    user_enc: LabelEncoder
    movie_enc: LabelEncoder
    # Optional features — populated when requested
    genre_matrix: Optional[np.ndarray] = None   # (num_movies, num_genres) float32
    num_genres: int = 0
    user_history: Optional[np.ndarray] = None   # (num_users, max_hist_len) int32
    item_text_embs: Optional[np.ndarray] = None         # (num_movies, 384) float32
    item_text_embs_padded: Optional[np.ndarray] = None  # (num_movies+1, 384) float32


def _download_movielens(raw_dir: str) -> tuple[str, str]:
    """Download and extract MovieLens Small if not already present."""
    zip_path = os.path.join(raw_dir, "ml-latest-small.zip")
    ratings_path = os.path.join(raw_dir, "ml-latest-small", "ratings.csv")
    movies_path = os.path.join(raw_dir, "ml-latest-small", "movies.csv")

    if not os.path.exists(ratings_path):
        print("Downloading MovieLens Small...")
        r = requests.get(MOVIELENS_URL, stream=True)
        r.raise_for_status()
        with open(zip_path, "wb") as f:
            for chunk in r.iter_content(chunk_size=8192):
                f.write(chunk)
        with zipfile.ZipFile(zip_path) as z:
            z.extractall(raw_dir)
        print("Download complete.")

    return ratings_path, movies_path


def _pad_or_truncate(seq: list, max_len: int, pad_val: int) -> np.ndarray:
    """Keep the last max_len elements (most recent), left-pad with pad_val."""
    seq = seq[-max_len:]
    padded = np.full(max_len, pad_val, dtype=np.int32)
    padded[max_len - len(seq):] = seq  # right-align (most recent at end)
    return padded


def load_movielens(
    data_dir: str,
    rating_threshold: float = 3.5,
    val_split: float = 0.1,
    test_split: float = 0.1,
    random_seed: int = 42,
    with_genres: bool = False,
    with_history: bool = False,
    max_hist_len: int = 50,
    with_text_embs: bool = False,
    sentence_model: str = "all-MiniLM-L6-v2",
    text_emb_dim: int = 384,
    encode_batch: int = 256,
) -> DataBundle:
    """
    Load and preprocess MovieLens Small dataset.

    Caches processed splits to data_dir/output/ to speed up repeated calls.
    Text embeddings are cached separately (expensive to recompute).

    Args:
        data_dir: Root data directory (raw/ and output/ subdirs created here).
        rating_threshold: Minimum rating to consider a positive interaction.
        val_split: Fraction of interactions for validation set.
        test_split: Fraction of interactions for test set.
        random_seed: Random seed for reproducibility.
        with_genres: Build genre multi-hot matrix for items.
        with_history: Build padded user history sequences.
        max_hist_len: Max history length (most recent kept, left-padded).
        with_text_embs: Encode item text with sentence-transformers.
        sentence_model: HuggingFace model name for text encoding.
        text_emb_dim: Expected output dimension of sentence model.
        encode_batch: Batch size for offline text encoding.

    Returns:
        DataBundle with all requested features populated.
    """
    np.random.seed(random_seed)

    raw_dir = os.path.join(data_dir, "raw")
    processed_dir = os.path.join(data_dir, "processed")
    os.makedirs(raw_dir, exist_ok=True)
    os.makedirs(processed_dir, exist_ok=True)

    # ── Download & load raw data ────────────────────────────────────────────
    ratings_path, movies_path = _download_movielens(raw_dir)
    ratings = pd.read_csv(ratings_path)
    movies = pd.read_csv(movies_path)

    # ── Filter positive interactions ────────────────────────────────────────
    pos_ratings = ratings[ratings["rating"] >= rating_threshold].copy()

    # ── Encode IDs ──────────────────────────────────────────────────────────
    user_enc = LabelEncoder()
    movie_enc = LabelEncoder()

    pos_ratings["user_idx"] = user_enc.fit_transform(pos_ratings["userId"])
    pos_ratings["movie_idx"] = movie_enc.fit_transform(pos_ratings["movieId"])

    num_users = int(pos_ratings["user_idx"].nunique())
    num_movies = int(pos_ratings["movie_idx"].nunique())
    pad_idx = num_movies  # sits just outside valid range [0, num_movies-1]

    # ── Temporal split ──────────────────────────────────────────────────────
    pos_ratings = pos_ratings.sort_values("timestamp").reset_index(drop=True)
    n = len(pos_ratings)
    train_end = int(n * (1 - val_split - test_split))
    val_end = int(n * (1 - test_split))

    train_df = pos_ratings.iloc[:train_end].copy()
    val_df = pos_ratings.iloc[train_end:val_end].copy()
    test_df = pos_ratings.iloc[val_end:].copy()

    print(f"Users: {num_users}  Movies: {num_movies}  PAD_IDX: {pad_idx}")
    print(f"Train: {len(train_df):,}  Val: {len(val_df):,}  Test: {len(test_df):,}")

    bundle = DataBundle(
        train_df=train_df,
        val_df=val_df,
        test_df=test_df,
        num_users=num_users,
        num_movies=num_movies,
        pad_idx=pad_idx,
        user_enc=user_enc,
        movie_enc=movie_enc,
    )

    # ── Genre matrix ────────────────────────────────────────────────────────
    if with_genres:
        movies["genre_list"] = movies["genres"].apply(
            lambda g: [] if g == "(no genres listed)" else g.split("|")
        )
        mlb = MultiLabelBinarizer()
        full_genre_matrix = mlb.fit_transform(movies["genre_list"]).astype(np.float32)
        movie_id_to_genre = dict(zip(movies["movieId"], full_genre_matrix))

        num_genres = len(mlb.classes_)
        genre_matrix = np.zeros((num_movies, num_genres), dtype=np.float32)
        for midx, movie_id in enumerate(movie_enc.classes_):
            if movie_id in movie_id_to_genre:
                genre_matrix[midx] = movie_id_to_genre[movie_id]

        bundle.genre_matrix = genre_matrix
        bundle.num_genres = num_genres
        print(f"Genre matrix: {genre_matrix.shape}")

    # ── User history ────────────────────────────────────────────────────────
    if with_history:
        user_history_raw = (
            train_df
            .sort_values("timestamp")
            .groupby("user_idx")["movie_idx"]
            .apply(list)
            .to_dict()
        )
        user_history = np.stack([
            _pad_or_truncate(user_history_raw.get(uid, []), max_hist_len, pad_idx)
            for uid in range(num_users)
        ])  # (num_users, max_hist_len)
        bundle.user_history = user_history
        actual_lens = np.sum(user_history != pad_idx, axis=1)
        print(f"History matrix: {user_history.shape}  "
              f"(mean len: {actual_lens.mean():.1f}, max: {actual_lens.max()})")

    # ── Text embeddings ──────────────────────────────────────────────────────
    if with_text_embs:
        emb_cache = os.path.join(processed_dir, "item_text_embeddings.npy")

        if os.path.exists(emb_cache):
            print(f"Loading cached text embeddings from {emb_cache}")
            item_text_embs = np.load(emb_cache)
        else:
            from sentence_transformers import SentenceTransformer
            movie_meta = movies.set_index("movieId")[["title", "genres"]].to_dict("index")

            def movie_to_text(movie_id: int) -> str:
                meta = movie_meta.get(movie_id, {"title": "Unknown", "genres": "(no genres listed)"})
                genres = meta["genres"].replace("|", ", ") if meta["genres"] != "(no genres listed)" else "no genre"
                return f"{meta['title']} | Genres: {genres}"

            movie_texts = [movie_to_text(mid) for mid in movie_enc.classes_]

            print(f"Encoding {len(movie_texts)} movies with '{sentence_model}'...")
            encoder = SentenceTransformer(sentence_model)
            t0 = time.time()
            item_text_embs = encoder.encode(
                movie_texts,
                batch_size=encode_batch,
                show_progress_bar=True,
                normalize_embeddings=True,
                convert_to_numpy=True,
            ).astype(np.float32)
            print(f"Encoding done in {time.time() - t0:.1f}s")
            np.save(emb_cache, item_text_embs)
            print(f"Cached to {emb_cache}")

        # Append zero row at pad_idx for safe history gather
        pad_row = np.zeros((1, item_text_embs.shape[1]), dtype=np.float32)
        item_text_embs_padded = np.vstack([item_text_embs, pad_row])

        bundle.item_text_embs = item_text_embs
        bundle.item_text_embs_padded = item_text_embs_padded
        print(f"Text embeddings: {item_text_embs.shape} (+1 padded row)")

    return bundle
