"""Build the search index: python -m src.indexer [--docs FOLDER ...]

Without --docs it indexes data/runbooks (downloaded) and data/documents (your own files).
"""
import argparse
from pathlib import Path

from . import config
from .chunking import make_chunks
from .document_loader import load_documents
from .embedding_generator import embed_texts
from .vector_db import save_index


def index_documents(*folders: Path, store: Path | None = None) -> int:
    sections, problems = load_documents(*folders)
    for problem in problems:
        print(f"Skipped {problem}")
    chunks = make_chunks(sections)
    if not chunks:
        raise SystemExit("Nothing to index. Run 'python -m src.download_data' or add files to data/documents.")
    save_index(embed_texts([c["search"] for c in chunks]), chunks, store)
    print(f"Indexed {len({c['source'] for c in chunks})} files as {len(chunks)} chunks")
    return len(chunks)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--docs", nargs="+", type=Path, default=[config.RUNBOOKS, config.DOCUMENTS])
    index_documents(*parser.parse_args().docs)
