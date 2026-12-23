# AGENTS.md

## Scope

This repository is a small Python RAG/FAISS script collection. Keep changes minimal and consistent with the existing scripts.

## Repository facts

- Tracked files: `.gitignore`, `requirements.txt`, `faiss_index/faiss_index.bin`, and four scripts under `scripts/`.
- `<data>` is ignored via `.gitignore` (`/data/`), as is `.env`.
- Scripts use absolute paths derived from `os.path.dirname(os.path.abspath(__file__))` and expect `data/` and `faiss_index/` as siblings of `scripts/`.
- Embedding model: `sentence-transformers/all-MiniLM-L6-v2`.
- Index type: `faiss.IndexFlatL2`, built from embeddings in `data/embeddings.pkl`.
- `scripts/query_rag.py` uses `HUGGINGFACE_API_KEY` and posts to `https://api-inference.huggingface.co/models/mistralai/Mistral-7B-Instruct-v0.3`.
- There is no test suite, packaging configuration, license file, or tracked `data/` directory.
- `requests` is used by `scripts/query_rag.py` but is not in `requirements.txt`.

## Working rules

- Do not commit `data/`, `.env`, secrets, model caches, or generated virtual environments.
- Do not invent features, endpoints, datasets, or schemas beyond what the scripts use (`data.json` is a list of objects with a `text` field; the pickle holds `(data, embeddings)`).
- Preserve existing author attribution and any license notices. Do not add a license unless the owner provides one.
- The scripts contain Russian comments and example queries; keep runtime behavior intact unless explicitly asked to change it.
- Avoid committing large binary artifacts or regenerating `faiss_index/faiss_index.bin` without intent.

## Useful commands

```bash
pytest            # no tests currently exist
python scripts/generate_embeddings.py
python scripts/create_faiss_index.py
python scripts/retrieve.py
python scripts/query_rag.py
```

Running the pipeline requires `data/data.json` and installed dependencies; `query_rag.py` also requires network access and a valid Hugging Face API key.
