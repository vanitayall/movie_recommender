import os
import pytest

from models.implicit_mf import ImplicitALSRecommender
from models.content_knn import ContentKNN


@pytest.fixture
def ensure_db():
    if not os.path.exists("movielens.duckdb"):
        pytest.skip("DuckDB not seeded; run make seed")


def test_implicit_save_load_roundtrip(ensure_db, tmp_path):
    model = ImplicitALSRecommender()
    model.fit("movielens.duckdb")
    path = tmp_path / "als.pkl"
    model.save(str(path))

    loaded = ImplicitALSRecommender()
    loaded.load(str(path))
    # recommend should return list
    assert isinstance(loaded.recommend(1, k=5), list)


def test_content_save_load_roundtrip(ensure_db, tmp_path):
    model = ContentKNN()
    model.fit("movielens.duckdb")
    path = tmp_path / "content.pkl"
    model.save(str(path))

    loaded = ContentKNN()
    loaded.load(str(path))
    assert isinstance(loaded.similar_items(1, k=5), list)
