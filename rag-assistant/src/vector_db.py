"""Save and load the FAISS index together with its chunks."""
import json
from pathlib import Path

import faiss
import numpy as np

from . import config


def save_index(vectors: np.ndarray, chunks: list[dict], folder: Path | None = None) -> None:
    folder = folder or config.STORE
    folder.mkdir(parents=True, exist_ok=True)
    index = faiss.IndexFlatIP(vectors.shape[1])  # inner product of unit vectors = cosine similarity
    index.add(vectors)
    faiss.write_index(index, str(folder / "faiss.index"))
    (folder / "chunks.json").write_text(json.dumps(chunks, ensure_ascii=False))


def load_index(folder: Path | None = None) -> tuple[faiss.Index, list[dict]]:
    folder = folder or config.STORE
    if not (folder / "faiss.index").exists():
        raise FileNotFoundError("There is no index yet. Run: python -m src.indexer")
    return faiss.read_index(str(folder / "faiss.index")), json.loads((folder / "chunks.json").read_text())
