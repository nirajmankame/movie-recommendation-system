"""Content-based and User-Item Collaborative Filtering Movie Recommender (NumPy + Pandas)."""

from __future__ import annotations

import math
import re
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

TOKEN_RE = re.compile(r"[a-z0-9]+")


def _cosine_similarity_matrix(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    safe_norms = np.where(norms == 0, 1.0, norms)
    normalized = matrix / safe_norms
    return normalized @ normalized.T


class MovieRecommender:
    def __init__(self, movies_df: pd.DataFrame, ratings_df: pd.DataFrame):
        self.movies_df = movies_df.copy().reset_index(drop=True)
        self.ratings_df = ratings_df.copy()

        self.movies_df["combined_features"] = (
            self.movies_df["genres"].fillna("") + " "
            + self.movies_df["genres"].fillna("") + " "
            + self.movies_df["director"].fillna("") + " "
            + self.movies_df["keywords"].fillna("")
        )
        self.content_sim = self._build_content_similarity()
        self.user_item_matrix = self.ratings_df.pivot_table(
            index="user_id", columns="movie_id", values="rating"
        ).fillna(0.0)
        self.user_sim = pd.DataFrame(
            _cosine_similarity_matrix(self.user_item_matrix.to_numpy(dtype=float)),
            index=self.user_item_matrix.index,
            columns=self.user_item_matrix.index,
        )

    @classmethod
    def from_csv(cls, movies_path: Path, ratings_path: Path) -> "MovieRecommender":
        return cls(pd.read_csv(movies_path), pd.read_csv(ratings_path))

    def _build_content_similarity(self) -> np.ndarray:
        docs = [TOKEN_RE.findall(text.lower()) for text in self.movies_df["combined_features"]]
        n_docs = len(docs)
        df_counts: Counter[str] = Counter()
        for tokens in docs:
            for term in set(tokens):
                df_counts[term] += 1

        vocab = {term: idx for idx, term in enumerate(sorted(df_counts))}
        idf = np.array(
            [math.log((1 + n_docs) / (1 + df_counts[t])) + 1.0 for t in sorted(df_counts)],
            dtype=float,
        )

        tfidf = np.zeros((n_docs, len(vocab)), dtype=float)
        for row_idx, tokens in enumerate(docs):
            if not tokens:
                continue
            counts = Counter(tokens)
            for term, count in counts.items():
                tfidf[row_idx, vocab[term]] = (count / len(tokens)) * idf[vocab[term]]

        return _cosine_similarity_matrix(tfidf)

    def recommend_content_based(self, title: str, top_n: int = 5) -> pd.DataFrame:
        matches = self.movies_df[self.movies_df["title"].str.lower() == title.lower()]
        if matches.empty:
            matches = self.movies_df[self.movies_df["title"].str.lower().str.contains(title.lower(), na=False)]
        if matches.empty:
            raise ValueError(f"Movie '{title}' not found in dataset.")

        idx = int(matches.index[0])
        scores = self.content_sim[idx].copy()
        scores[idx] = -1.0  # Exclude the query movie itself
        top_indices = np.argsort(scores)[::-1][:top_n]

        result = self.movies_df.iloc[top_indices][["movie_id", "title", "genres", "director", "year"]].copy()
        result["similarity_score"] = np.round(scores[top_indices], 4)
        return result.reset_index(drop=True)

    def recommend_user_based(self, user_id: int, top_n: int = 5) -> pd.DataFrame:
        if user_id not in self.user_item_matrix.index:
            raise ValueError(f"User ID {user_id} not found. Available users: {list(self.user_item_matrix.index)}")

        user_ratings = self.user_item_matrix.loc[user_id]
        unseen_movie_ids = user_ratings[user_ratings == 0.0].index

        sim_series = self.user_sim.loc[user_id].drop(index=user_id)
        predictions = []

        for movie_id in unseen_movie_ids:
            col = self.user_item_matrix[movie_id].drop(index=user_id)
            rated_mask = col > 0.0
            if not rated_mask.any():
                continue
            weights = sim_series[rated_mask]
            denom = float(np.sum(np.abs(weights)))
            if denom == 0.0:
                continue
            pred_rating = float(np.dot(weights, col[rated_mask]) / denom)
            predictions.append((movie_id, pred_rating))

        predictions.sort(key=lambda item: item[1], reverse=True)
        top_preds = predictions[:top_n]
        pred_map = dict(top_preds)

        result = self.movies_df[self.movies_df["movie_id"].isin(pred_map.keys())][
            ["movie_id", "title", "genres", "director", "year"]
        ].copy()
        result["predicted_rating"] = result["movie_id"].map(pred_map).round(2)
        return result.sort_values("predicted_rating", ascending=False).reset_index(drop=True)

    def recommend_hybrid(self, user_id: int, seed_title: str, top_n: int = 5, content_weight: float = 0.5) -> pd.DataFrame:
        content_all = self.recommend_content_based(seed_title, top_n=len(self.movies_df) - 1)
        user_all = self.recommend_user_based(user_id, top_n=len(self.movies_df))

        merged = content_all.merge(
            user_all[["movie_id", "predicted_rating"]],
            on="movie_id",
            how="inner",
        )
        merged["norm_rating"] = merged["predicted_rating"] / 5.0
        merged["hybrid_score"] = (
            content_weight * merged["similarity_score"]
            + (1.0 - content_weight) * merged["norm_rating"]
        ).round(4)
        return merged.sort_values("hybrid_score", ascending=False).head(top_n).reset_index(drop=True)
