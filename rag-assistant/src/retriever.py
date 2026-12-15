import numpy as np
import faiss
from .vector_db import load_index
from sentence_transformers import SentenceTransformer

def retrieve(query: str, top_k: int = 5):
    index, meta = load_index()
    if index is None:
        return []
    model = SentenceTransformer('all-MiniLM-L6-v2')
    q_emb = model.encode([query], convert_to_numpy=True)
    faiss.normalize_L2(q_emb)
    D, I = index.search(q_emb, top_k)
    results = []
    for idx in I[0]:
        results.append({'chunk': meta['chunks'][idx], 'meta': meta['metas'][idx]})
    return results
