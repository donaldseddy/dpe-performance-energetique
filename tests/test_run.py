import logging
import sys
from unittest.mock import patch

import pandas as pd
import pytest

import config as C
import run


def _argv(monkeypatch, *args):
    monkeypatch.setattr(sys, "argv", ["run.py", *args])


@pytest.fixture
def steps():
    """Mocke chaque étape et la lecture des fichiers intermédiaires."""
    with patch.object(run, "extract") as e, patch.object(run, "clean") as c, \
         patch.object(run, "run_transform") as t, patch.object(run, "train") as tr, \
         patch.object(run.pd, "read_csv", return_value="RAW"), \
         patch.object(run.pd, "read_parquet", return_value="CLEAN"):
        tr.return_value = pd.DataFrame({"mae": [1.23456]})
        yield SimpleNs(extract=e, clean=c, transform=t, train=tr)


class SimpleNs:
    def __init__(self, **kw):
        self.__dict__.update(kw)


def test_setup_logging_writes_to_file_and_console(restore_logging):
    run.setup_logging()
    root = logging.getLogger()
    assert len(root.handlers) == 2
    logging.getLogger("test").info("message de test")
    for h in root.handlers:
        h.flush()
    assert "message de test" in (C.LOGS / "pipeline.log").read_text(encoding="utf-8")


def test_setup_logging_removes_preexisting_handlers(restore_logging):
    logging.getLogger().addHandler(logging.NullHandler())
    run.setup_logging()
    assert not any(isinstance(h, logging.NullHandler) for h in logging.getLogger().handlers)


def test_main_runs_all_steps_by_default(monkeypatch, steps, capsys):
    _argv(monkeypatch)
    run.main()
    steps.extract.assert_called_once_with(C.MAX_ROWS)
    steps.clean.assert_called_once_with("RAW")
    steps.transform.assert_called_once_with("CLEAN")
    steps.train.assert_called_once_with(tune=True, n_iter=C.N_ITER_TUNE)
    assert "1.235" in capsys.readouterr().out


def test_main_runs_only_selected_steps(monkeypatch, steps):
    _argv(monkeypatch, "--steps", "clean,transform")
    run.main()
    steps.extract.assert_not_called()
    steps.train.assert_not_called()
    steps.clean.assert_called_once()
    steps.transform.assert_called_once()


def test_main_passes_cli_options_to_train_and_extract(monkeypatch, steps):
    _argv(monkeypatch, "--no-tune", "--n-iter", "3", "--max-rows", "500")
    run.main()
    steps.extract.assert_called_once_with(500)
    steps.train.assert_called_once_with(tune=False, n_iter=3)


@pytest.mark.parametrize("exc", [run.ExtractionError("x"), FileNotFoundError("f"), KeyError("k"), ValueError("v")])
def test_main_exits_with_code_1_on_expected_errors(monkeypatch, steps, exc):
    _argv(monkeypatch)
    steps.extract.side_effect = exc
    with pytest.raises(SystemExit) as e:
        run.main()
    assert e.value.code == 1
    steps.clean.assert_not_called()


def test_main_does_not_swallow_unexpected_errors(monkeypatch, steps):
    _argv(monkeypatch)
    steps.extract.side_effect = RuntimeError("inattendu")
    with pytest.raises(RuntimeError):
        run.main()
