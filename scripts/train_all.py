import os

from models.implicit_mf import ImplicitALSRecommender
from models.content_knn import ContentKNN

DB_PATH = os.environ.get("DUCKDB_PATH", "movielens.duckdb")
ALS_PATH = os.environ.get("ALS_PATH", "models_artifacts/als.pkl")
CONTENT_PATH = os.environ.get("CONTENT_PATH", "models_artifacts/content.pkl")


def main() -> None:
    os.makedirs("models_artifacts", exist_ok=True)
    als = ImplicitALSRecommender()
    als.fit(DB_PATH)
    als.save(ALS_PATH)

    content = ContentKNN()
    content.fit(DB_PATH)
    content.save(CONTENT_PATH)

    print("Saved:", ALS_PATH, CONTENT_PATH)


if __name__ == "__main__":
    main()
