# PLAN.md

## Current state

This repository contains a baseline RAG prototype in four scripts:

1. `generate_embeddings.py` — JSON text data to sentence embeddings pickle.
2. `create_faiss_index.py` — embedding pickle to an L2 FAISS index.
3. `retrieve.py` — top-k retrieval with a hard-coded example query.
4. `query_rag.py` — retrieval plus a Hugging Face Inference API call with a hard-coded prompt.

The tracked FAISS index is present, while the ignored `data/` inputs are not. Docs (`README.md`, `AGENTS.md`, `PLAN.md`) describe only observable behavior.

## Known gaps in the current code

- `requests` is imported by `query_rag.py` but omitted from `requirements.txt`.
- The query and model endpoint are hard-coded; no CLI arguments or configuration exist beyond `HUGGINGFACE_API_KEY`.
- No tests, error handling, or validation for missing/malformed data or API responses.
- No license file is present.
- No API service or persistence layer exists; scripts are standalone.

## Maintenance plan

- Keep documentation aligned with actual scripts and avoid describing unimplemented functionality as available.
- If dependencies are corrected later, add `requests` to `requirements.txt` only with explicit approval.
- If functionality is added later, update the README usage and plan simultaneously.
- Preserve author attribution and do not add a license without the owner's decision.
- Do not commit ignored `data/`, `.env`, secrets, or large regenerated binaries unintentionally.
