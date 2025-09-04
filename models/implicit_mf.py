from __future__ import annotations

import os
import pickle
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import duckdb
import numpy as np
import pandas as pd
from implicit.als import AlternatingLeastSquares
from scipy import sparse

from utils.metrics import recall_at_k, average_precision_at_k, ndcg_at_k


@dataclass
class ImplicitALSConfig:
    factors: int = 64
    regularization: float = 0.01
    iterations: int = 20
    alpha: float = 40.0
    bin_threshold: float = 3.5
    random_state: int = 42


class ImplicitALSRecommender:
    def __init__(self, config: Optional[ImplicitALSConfig] = None) -> None:
        self.config = config or ImplicitALSConfig()
        self.model = AlternatingLeastSquares(
            factors=self.config.factors,
            regularization=self.config.regularization,
            iterations=self.config.iterations,
            random_state=self.config.random_state,
        )
        self.user_id_to_index: Dict[int, int] = {}
        self.item_id_to_index: Dict[int, int] = {}
        self.index_to_user_id: List[int] = []
        self.index_to_item_id: List[int] = []
        self.user_items: Optional[sparse.csr_matrix] = None

    def _load_interactions(self, db_path: str) -> Tuple[sparse.csr_matrix, pd.DataFrame]:
        con = duckdb.connect(db_path)
        try:
            ratings = con.execute(
                "SELECT user_id, item_id, rating FROM movielens.ratings"
            ).df()
        finally:
            con.close()
        # binarize implicit signal
        ratings["implicit"] = (ratings["rating"] >= self.config.bin_threshold).astype(int)
        # build mappings
        unique_users = ratings["user_id"].unique()
        unique_items = ratings["item_id"].unique()
        self.user_id_to_index = {u: i for i, u in enumerate(sorted(unique_users))}
        self.item_id_to_index = {m: i for i, m in enumerate(sorted(unique_items))}
        self.index_to_user_id = [u for u, _ in sorted(self.user_id_to_index.items(), key=lambda x: x[1])]
        self.index_to_item_id = [m for m, _ in sorted(self.item_id_to_index.items(), key=lambda x: x[1])]
        rows = ratings["user_id"].map(self.user_id_to_index)
        cols = ratings["item_id"].map(self.item_id_to_index)
        data = (ratings["implicit"] * self.config.alpha).astype(float)
        mat = sparse.csr_matrix((data, (rows, cols)), shape=(len(unique_users), len(unique_items)))
        return mat, ratings

    def fit(self, db_path: str) -> None:
        user_items, _ = self._load_interactions(db_path)
        self.user_items = user_items
        # implicit expects item-user matrix for training
        self.model.fit(user_items.T)

    def recommend(self, user_id: int, k: int = 10, filter_seen: bool = True) -> List[int]:
        if user_id not in self.user_id_to_index or self.user_items is None:
            return []
        uidx = self.user_id_to_index[user_id]
        seen = self.user_items[uidx].indices if filter_seen else None
        indices, _ = self.model.recommend(
            userid=uidx,
            user_items=self.user_items,
            N=k,
            filter_items=seen,
            recalculate_user=False,
        )
        return [self.index_to_item_id[i] for i in indices]

    def similar_items(self, item_id: int, k: int = 10) -> List[int]:
        if item_id not in self.item_id_to_index:
            return []
        iidx = self.item_id_to_index[item_id]
        indices, _ = self.model.similar_items(iidx, N=k)
        return [self.index_to_item_id[i] for i in indices]

    def evaluate(self, db_path: str, k: int = 10, holdout_ratio: float = 0.2) -> Dict[str, float]:
        # simple random per-user holdout
        con = duckdb.connect(db_path)
        try:
            df = con.execute(
                "SELECT user_id, item_id, rating FROM movielens.ratings"
            ).df()
        finally:
            con.close()
        df = df.sample(frac=1.0, random_state=self.config.random_state)
        # build per-user splits
        train_rows = []
        test_truth: Dict[int, List[int]] = {}
        for uid, g in df.groupby("user_id"):
            n_hold = max(1, int(len(g) * holdout_ratio))
            test_items = g.head(n_hold)["item_id"].tolist()
            train_rows.append(g.tail(len(g) - n_hold))
            test_truth[uid] = test_items
        train_df = pd.concat(train_rows) if train_rows else df

        # rebuild a temporary DB-less matrix
        all_users = sorted(train_df["user_id"].unique())
        all_items = sorted(train_df["item_id"].unique())
        self.user_id_to_index = {u: i for i, u in enumerate(all_users)}
        self.item_id_to_index = {m: i for i, m in enumerate(all_items)}
        self.index_to_user_id = all_users
        self.index_to_item_id = all_items

        rows = train_df["user_id"].map(self.user_id_to_index)
        cols = train_df["item_id"].map(self.item_id_to_index)
        data = ((train_df["rating"] >= self.config.bin_threshold).astype(int) * self.config.alpha).astype(float)
        self.user_items = sparse.csr_matrix((data, (rows, cols)), shape=(len(all_users), len(all_items)))
        self.model.fit(self.user_items.T)

        preds: List[List[int]] = []
        truths: List[List[int]] = []
        for uid in all_users:
            truths.append([i for i in test_truth.get(uid, []) if i in self.item_id_to_index])
            preds.append(self.recommend(uid, k=k))

        return {
            "recall@k": recall_at_k(truths, preds, k),
            "map@k": average_precision_at_k(truths, preds, k),
            "ndcg@k": ndcg_at_k(truths, preds, k),
        }

    def save(self, path: str) -> None:
        os.makedirs(os.path.dirname(path), exist_ok=True) if os.path.dirname(path) else None
        with open(path, "wb") as f:
            pickle.dump(
                {
                    "config": self.config,
                    "user_id_to_index": self.user_id_to_index,
                    "item_id_to_index": self.item_id_to_index,
                    "index_to_user_id": self.index_to_user_id,
                    "index_to_item_id": self.index_to_item_id,
                    "user_factors": self.model.user_factors,
                    "item_factors": self.model.item_factors,
                },
                f,
            )

    def load(self, path: str) -> None:
        with open(path, "rb") as f:
            obj = pickle.load(f)
        self.config = obj["config"]
        self.user_id_to_index = obj["user_id_to_index"]
        self.item_id_to_index = obj["item_id_to_index"]
        self.index_to_user_id = obj["index_to_user_id"]
        self.index_to_item_id = obj["index_to_item_id"]
        # rebuild model with loaded factors
        self.model = AlternatingLeastSquares(
            factors=len(obj["user_factors"][0]),
            regularization=self.config.regularization,
            iterations=self.config.iterations,
            random_state=self.config.random_state,
        )
        self.model.user_factors = np.array(obj["user_factors"])  # type: ignore[attr-defined]
        self.model.item_factors = np.array(obj["item_factors"])  # type: ignore[attr-defined]
