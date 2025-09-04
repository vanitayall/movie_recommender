# rec-sys-ml-movielens

End-to-end MovieLens 100k recommender system with implicit ALS, SBERT+FAISS content KNN, blending, and FastAPI.

## Quickstart

```bash
# Create venv and install
python3 -m venv .venv && source .venv/bin/activate
pip install -e .[dev]
pre-commit install

# Seed data to DuckDB
make seed

# Train models
make train

# Run API
make api

# Run tests
make test
```

## Stack
- pandas, numpy, scikit-learn, implicit, sentence-transformers, faiss-cpu, duckdb
- FastAPI + uvicorn
- pytest

## Project structure
```
data/              # ingestion scripts to DuckDB star schema
models/            # implicit MF and content KNN
blend/             # blender with weighted fusion + MMR
app/               # FastAPI app
configs/           # YAML configs
notebooks/         # offline evaluations
scripts/           # CLI entrypoints
tests/             # unit tests
```

## Offline → Online workflow
- Ingest MovieLens 100k to DuckDB star schema (`users`, `items`, `ratings`).
- Train implicit MF (ALS) and content-based KNN (SBERT + FAISS).
- Evaluate offline with Rec@K, MAP@K, NDCG; test metrics, save/load, API 200s.
- Blend using weighted fusion and MMR for diversity. Hyperparameters in YAML.
- Serve with FastAPI endpoints: `/recommend/{user_id}`, `/similar/{item_id}`, `/search?q=...`.

## Edge cases handled
- Cold-start users/items: content-based fallbacks and popularity priors.
- Empty or short queries in search; Unicode normalization.
- Robust model persistence and id-mapping.

## License
MIT
