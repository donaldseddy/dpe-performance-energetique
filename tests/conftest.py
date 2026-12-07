import logging

import pytest

import config as C


@pytest.fixture(autouse=True)
def tmp_paths(tmp_path, monkeypatch):
    """Redirige tous les chemins de config vers un dossier temporaire (aucun fichier réel touché)."""
    for name in ("RAW", "PROC", "MODELS", "REPORTS", "LOGS"):
        d = tmp_path / name.lower()
        d.mkdir()
        monkeypatch.setattr(C, name, d)
    monkeypatch.setattr(C, "LOCAL_CSV", C.RAW / "dpe_logements.csv")
    monkeypatch.setattr(C, "MLFLOW_URI", f"sqlite:///{tmp_path / 'mlflow.db'}")
    return tmp_path


@pytest.fixture
def restore_logging():
    """Restaure le logger racine après un test qui le reconfigure."""
    root = logging.getLogger()
    handlers, level = root.handlers[:], root.level
    yield
    for h in root.handlers[:]:
        root.removeHandler(h)
        h.close()
    for h in handlers:
        root.addHandler(h)
    root.setLevel(level)
