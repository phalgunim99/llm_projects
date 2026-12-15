import argparse, os, json
from .document_loader import load_documents
from .chunking import chunk_text
from .embedding_generator import embed_texts
from .vector_db import save_index
import numpy as np
import faiss

def index_documents(docs_folder: str):
    docs = load_documents(docs_folder)
    chunks = []
    metas = []
    for d in docs:
        for c in chunk_text(d['text']):
            chunks.append(c)
            metas.append({'source': d['path']})
    print(f'Prepared {len(chunks)} chunks')
    embs = embed_texts(chunks)
    dim = embs.shape[1]
    index = faiss.IndexFlatIP(dim)
    faiss.normalize_L2(embs)
    index.add(embs)
    save_index(index, {'chunks': chunks, 'metas': metas})
    print('Index saved.')

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--docs', default='data/documents')
    args = parser.parse_args()
    index_documents(args.docs)
