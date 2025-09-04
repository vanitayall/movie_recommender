from __future__ import annotations

import os
from typing import Dict, List, Optional

import duckdb
from fastapi import FastAPI, HTTPException, Query

from models.implicit_mf import ImplicitALSRecommender
from models.content_knn import ContentKNN

DB_PATH = os.environ.get("DUCKDB_PATH", "movielens.duckdb")
ALS_PATH = os.environ.get("ALS_PATH", "models_artifacts/als.pkl")
CONTENT_PATH = os.environ.get("CONTENT_PATH", "models_artifacts/content.pkl")

app = FastAPI(title="MovieLens Recommender API")

als_model: Optional[ImplicitALSRecommender] = None
content_model: Optional[ContentKNN] = None


def _ensure_models_loaded() -> None:
    global als_model, content_model
    if als_model is None:
        als_model = ImplicitALSRecommender()
        if os.path.exists(ALS_PATH):
            als_model.load(ALS_PATH)
        else:
            als_model.fit(DB_PATH)
    if content_model is None:
        content_model = ContentKNN()
        if os.path.exists(CONTENT_PATH):
            content_model.load(CONTENT_PATH)
        else:
            content_model.fit(DB_PATH)


@app.get("/recommend/{user_id}")
async def recommend(user_id: int, k: int = 10) -> Dict[str, List[int]]:
    _ensure_models_loaded()
    assert als_model is not None
    recs = als_model.recommend(user_id, k=k)
    if not recs:
        # cold-start: fall back to popular items
        con = duckdb.connect(DB_PATH)
        try:
            df = con.execute(
                """
                SELECT item_id
                FROM movielens.ratings
                GROUP BY item_id
                ORDER BY COUNT(*) DESC
                LIMIT ?
                """,
                [k],
            ).df()
        finally:
            con.close()
        recs = df["item_id"].tolist()
    return {"user_id": user_id, "items": recs}


@app.get("/similar/{item_id}")
async def similar(item_id: int, k: int = 10) -> Dict[str, List[int]]:
    _ensure_models_loaded()
    assert content_model is not None
    sims = content_model.similar_items(item_id, k=k)
    if not sims:
        raise HTTPException(status_code=404, detail="Item not found")
    return {"item_id": item_id, "items": sims}


@app.get("/search")
async def search(q: str = Query("", min_length=1), k: int = 10) -> Dict[str, List[int]]:
    _ensure_models_loaded()
    assert content_model is not None
    items = content_model.search(q, k=k)
    return {"query": q, "items": items}
