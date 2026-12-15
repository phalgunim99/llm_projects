from sentence_transformers import SentenceTransformer
import numpy as np

MODEL_NAME = 'all-MiniLM-L6-v2'

def get_model():
    return SentenceTransformer(MODEL_NAME)

def embed_texts(texts):
    model = get_model()
    embs = model.encode(texts, show_progress_bar=False, convert_to_numpy=True)
    return embs
