import pytest


@pytest.fixture(autouse=True)
def default_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep a developer's .env file from changing what the tests cover."""
    for name in ("KAIRO_MODE", "KAIRO_EMBEDDINGS", "KAIRO_ANSWERER", "KAIRO_EXPERIMENT"):
        monkeypatch.delenv(name, raising=False)
