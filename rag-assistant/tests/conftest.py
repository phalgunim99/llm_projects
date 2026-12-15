import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import config, download_data  # noqa: E402
from src.indexer import index_documents  # noqa: E402
from src.retriever import Retriever  # noqa: E402


@pytest.fixture(autouse=True)
def no_llm(monkeypatch):
    """Tests never call a real LLM, whatever is in .env."""
    monkeypatch.setattr(config, "LLM_BASE_URL", "")


@pytest.fixture(scope="session")
def retriever(tmp_path_factory):
    if not config.ALERTS.exists():
        download_data.main()
    store = tmp_path_factory.mktemp("store")
    index_documents(config.RUNBOOKS, config.DOCUMENTS, store=store)
    return Retriever(store)
