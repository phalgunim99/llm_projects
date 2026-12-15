# RAG Assistant - Project Skeleton
Lightweight Retrieval-Augmented Generation skeleton using FAISS + sentence-transformers.

## Quick start
1. Install requirements:
   ```bash
   pip install -r requirements.txt
   ```
2. Index documents:
   ```bash
   python -m src.indexer --docs data/documents
   ```
3. Run API:
   ```bash
   uvicorn src.api:app --reload --port 8001
   ```
4. Run UI:
   ```bash
   streamlit run src/ui.py
   ```
