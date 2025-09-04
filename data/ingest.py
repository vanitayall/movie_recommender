import os
import zipfile
import io
from typing import Tuple

import duckdb
import pandas as pd
import requests

MOVIELENS_URL = "https://files.grouplens.org/datasets/movielens/ml-100k.zip"
DEFAULT_DUCKDB = os.environ.get("DUCKDB_PATH", "movielens.duckdb")


def download_movielens() -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    resp = requests.get(MOVIELENS_URL, timeout=60)
    resp.raise_for_status()
    with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
        # u.data: user_id\titem_id\trating\ttimestamp
        with zf.open("ml-100k/u.data") as f:
            ratings = pd.read_csv(
                f,
                sep="\t",
                names=["user_id", "item_id", "rating", "timestamp"],
                engine="python",
            )
        # u.user: user id | age | gender | occupation | zip code
        with zf.open("ml-100k/u.user") as f:
            users = pd.read_csv(
                f,
                sep="|",
                names=["user_id", "age", "gender", "occupation", "zip"],
                engine="python",
            )
        # u.item: movie id | title | release date | video release date | IMDb URL | genres (19 flags)
        # We'll parse title and genres; ignore dates and url for now
        with zf.open("ml-100k/u.item") as f:
            items = pd.read_csv(
                f,
                sep="|",
                header=None,
                encoding_errors="ignore",
                engine="python",
            )
        # Assign columns
        genre_cols = [
            "unknown","Action","Adventure","Animation","Children's","Comedy","Crime","Documentary",
            "Drama","Fantasy","Film-Noir","Horror","Musical","Mystery","Romance","Sci-Fi","Thriller","War","Western",
        ]
        item_cols = [
            "item_id","title","release_date","video_release_date","imdb_url",
        ] + genre_cols
        items.columns = item_cols
        # Build genres string
        items["genres"] = (
            items[genre_cols]
            .astype(int)
            .apply(lambda r: ", ".join([c for c, v in r.items() if v == 1]) or "unknown", axis=1)
        )
        items = items[["item_id", "title", "genres"]]
    return users, items, ratings


def write_star_schema(db_path: str = DEFAULT_DUCKDB) -> None:
    users, items, ratings = download_movielens()

    con = duckdb.connect(db_path)
    try:
        con.execute("PRAGMA enable_object_cache");
        con.execute("CREATE SCHEMA IF NOT EXISTS movielens")
        con.execute("DROP TABLE IF EXISTS movielens.users")
        con.execute("DROP TABLE IF EXISTS movielens.items")
        con.execute("DROP TABLE IF EXISTS movielens.ratings")

        con.execute(
            "CREATE TABLE movielens.users (user_id INTEGER PRIMARY KEY, age INTEGER, gender VARCHAR, occupation VARCHAR, zip VARCHAR)"
        )
        con.execute(
            "CREATE TABLE movielens.items (item_id INTEGER PRIMARY KEY, title VARCHAR, genres VARCHAR)"
        )
        con.execute(
            "CREATE TABLE movielens.ratings (user_id INTEGER, item_id INTEGER, rating INTEGER, timestamp BIGINT)"
        )

        con.register("users_df", users)
        con.register("items_df", items)
        con.register("ratings_df", ratings)
        con.execute("INSERT INTO movielens.users SELECT * FROM users_df")
        con.execute("INSERT INTO movielens.items SELECT * FROM items_df")
        con.execute("INSERT INTO movielens.ratings SELECT * FROM ratings_df")
    finally:
        con.close()


if __name__ == "__main__":
    write_star_schema()
