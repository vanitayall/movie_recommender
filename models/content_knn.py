from __future__ import annotations

import os
import pickle
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import duckdb
import faiss  # type: ignore
import numpy as np
from sentence_transformers import SentenceTransformer


@dataclass
class ContentKNNConfig:
    model_name: str = "sentence-transformers/all-MiniLM-L6-v2"
    normalize: bool = True


class ContentKNN:
    def __init__(self, config: Optional[ContentKNNConfig] = None) -> None:
        self.config = config or ContentKNNConfig()
        self.model: Optional[SentenceTransformer] = None
        self.index: Optional[faiss.Index] = None
        self.item_id_to_index: Dict[int, int] = {}
        self.index_to_item_id: List[int] = []
        self.item_texts: List[str] = []
        self.embeddings: Optional[np.ndarray] = None

    def _load_items(self, db_path: str) -> List[Tuple[int, str]]:
        con = duckdb.connect(db_path)
        try:
            df = con.execute("SELECT item_id, title, genres FROM movielens.items").df()
        finally:
            con.close()
        texts = (df["title"].astype(str) + " | " + df["genres"].astype(str)).tolist()
        return list(zip(df["item_id"].tolist(), texts))

    def fit(self, db_path: str) -> None:
        pairs = self._load_items(db_path)
        self.item_id_to_index = {iid: i for i, (iid, _) in enumerate(pairs)}
        self.index_to_item_id = [iid for iid, _ in pairs]
        self.item_texts = [t for _, t in pairs]
        # embed
        self.model = self.model or SentenceTransformer(self.config.model_name)
        emb = self.model.encode(self.item_texts, normalize_embeddings=self.config.normalize, show_progress_bar=False)
        self.embeddings = np.asarray(emb, dtype=np.float32)
        # build FAISS index (cosine via inner product on normalized vectors)
        dim = self.embeddings.shape[1]
        self.index = faiss.IndexFlatIP(dim)
        self.index.add(self.embeddings)

    def similar_items(self, item_id: int, k: int = 10) -> List[int]:
        if self.index is None or item_id not in self.item_id_to_index:
            return []
        iidx = self.item_id_to_index[item_id]
        vec = self.embeddings[iidx : iidx + 1]
        _, idxs = self.index.search(vec, k)
        return [self.index_to_item_id[i] for i in idxs[0]]

    def search(self, query: str, k: int = 10) -> List[int]:
        if self.index is None:
            return []
        self.model = self.model or SentenceTransformer(self.config.model_name)
        q = self.model.encode([query], normalize_embeddings=self.config.normalize)
        q = np.asarray(q, dtype=np.float32)
        _, idxs = self.index.search(q, k)
        return [self.index_to_item_id[i] for i in idxs[0]]

    def save(self, path: str) -> None:
        os.makedirs(os.path.dirname(path), exist_ok=True) if os.path.dirname(path) else None
        with open(path, "wb") as f:
            pickle.dump(
                {
                    "config": self.config,
                    "item_id_to_index": self.item_id_to_index,
                    "index_to_item_id": self.index_to_item_id,
                    "item_texts": self.item_texts,
                    "embeddings": self.embeddings,
                },
                f,
            )

    def load(self, path: str) -> None:
        with open(path, "rb") as f:
            obj = pickle.load(f)
        self.config = obj["config"]
        self.item_id_to_index = obj["item_id_to_index"]
        self.index_to_item_id = obj["index_to_item_id"]
        self.item_texts = obj["item_texts"]
        self.embeddings = obj["embeddings"]
        dim = self.embeddings.shape[1]
        self.index = faiss.IndexFlatIP(dim)
        if self.embeddings is not None:
            self.index.add(self.embeddings)
