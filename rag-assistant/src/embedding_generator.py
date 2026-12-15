"""Turn text into vectors with a small local model (about 90 MB, downloaded once)."""
from functools import lru_cache

import numpy as np

from . import config


@lru_cache(maxsize=1)
def get_model():
    from fastembed import TextEmbedding

    extra = {"specific_model_path": config.EMBED_MODEL_PATH} if config.EMBED_MODEL_PATH else {}
    return TextEmbedding(config.EMBED_MODEL, **extra)


def embed_texts(texts: list[str]) -> np.ndarray:
    vectors = np.array(list(get_model().embed(texts)), dtype=np.float32)
    return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)
