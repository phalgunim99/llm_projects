import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import config, data_preprocessing  # noqa: E402
from src.inference import Assistant  # noqa: E402


@pytest.fixture(autouse=True)
def no_llm(monkeypatch):
    """Tests never call a real LLM, whatever is in .env."""
    monkeypatch.setattr(config, "LLM_BASE_URL", "")


@pytest.fixture(scope="session")
def law():
    if not config.LAW_JSON.exists():
        data_preprocessing.main()
    return data_preprocessing.load()


@pytest.fixture(scope="session")
def assistant(law):
    return Assistant(law)
