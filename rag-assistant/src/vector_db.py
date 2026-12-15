import faiss
import numpy as np
import os
import json

INDEX_DIR = 'vector_store'

def save_index(index, meta):
    os.makedirs(INDEX_DIR, exist_ok=True)
    faiss.write_index(index, os.path.join(INDEX_DIR, 'faiss.index'))
    with open(os.path.join(INDEX_DIR, 'meta.json'), 'w') as f:
        json.dump(meta, f)

def load_index():
    path = os.path.join(INDEX_DIR, 'faiss.index')
    if not os.path.exists(path):
        return None, None
    index = faiss.read_index(path)
    with open(os.path.join(INDEX_DIR, 'meta.json')) as f:
        meta = json.load(f)
    return index, meta
