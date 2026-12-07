from unittest.mock import MagicMock, patch

import pandas as pd
import pytest
import requests

import config as C
from src import extract as E
from tests.helpers import make_raw


@pytest.fixture(autouse=True)
def no_sleep():
    with patch.object(E.time, "sleep") as s:
        yield s


def _resp(payload):
    r = MagicMock()
    r.json.return_value = payload
    return r


# ---------------- _get ----------------
def test_get_returns_json_on_first_try(no_sleep):
    with patch.object(E.requests, "get", return_value=_resp({"a": 1})) as g:
        assert E._get("http://x", {"p": 1}) == {"a": 1}
    g.assert_called_once_with("http://x", params={"p": 1}, timeout=60)
    no_sleep.assert_not_called()


def test_get_retries_then_succeeds(no_sleep):
    with patch.object(E.requests, "get", side_effect=[requests.ConnectionError("boom"), _resp({"ok": 1})]):
        assert E._get("http://x") == {"ok": 1}
    no_sleep.assert_called_once_with(1)


def test_get_raises_after_all_retries(no_sleep):
    with patch.object(E.requests, "get", side_effect=requests.Timeout("t")) as g:
        with pytest.raises(E.ExtractionError, match="injoignable"):
            E._get("http://x")
    assert g.call_count == 4
    assert [c.args[0] for c in no_sleep.call_args_list] == [1, 2, 4, 8]


def test_get_retries_on_http_error():
    bad = MagicMock()
    bad.raise_for_status.side_effect = requests.HTTPError("500")
    with patch.object(E.requests, "get", return_value=bad) as g:
        with pytest.raises(E.ExtractionError):
            E._get("http://x", retries=2)
    assert g.call_count == 2


def test_get_retries_on_invalid_json():
    bad = MagicMock()
    bad.json.side_effect = ValueError("not json")
    with patch.object(E.requests, "get", return_value=bad):
        with pytest.raises(E.ExtractionError):
            E._get("http://x", retries=1)


# ---------------- from_api ----------------
def test_from_api_follows_pagination_and_builds_params():
    pages = [{"results": [{"a": 1}, {"a": 2}], "next": "http://next"}, {"results": [{"a": 3}]}]
    with patch.object(E, "_get", side_effect=pages) as g:
        df = E.from_api(10)
    assert df["a"].tolist() == [1, 2, 3]
    url, params = g.call_args_list[0].args
    assert url == f"{C.API_BASE}/{C.DATASET_ID}/lines"
    assert params == {"size": 10, "qs": C.API_QS, "format": "json", "select": ",".join(C.COLUMNS)}
    assert g.call_args_list[1].args == ("http://next",)


def test_from_api_stops_at_max_rows():
    with patch.object(E, "_get", return_value={"results": [{"a": i} for i in range(5)], "next": "http://n"}) as g:
        df = E.from_api(3)
    assert len(df) == 3
    assert g.call_count == 1  # on ne demande pas la page suivante


def test_from_api_page_size_capped_by_config():
    with patch.object(E, "_get", return_value={"results": []}) as g:
        E.from_api(10 ** 9)
    assert g.call_args.args[1]["size"] == C.PAGE_SIZE


def test_from_api_empty_results():
    with patch.object(E, "_get", return_value={}):
        assert E.from_api(5).empty


# ---------------- extract ----------------
def test_extract_from_api_writes_raw_csv():
    raw = make_raw(10)
    with patch.object(E, "from_api", return_value=raw) as fa:
        out = E.extract(10)
    fa.assert_called_once_with(10)
    assert len(out) == 10
    saved = pd.read_csv(C.RAW / "dpe_raw.csv")
    assert list(saved.columns) == C.COLUMNS and len(saved) == 10


def test_extract_falls_back_to_local_csv():
    with patch.object(E, "from_api", side_effect=E.ExtractionError("down")), \
         patch.object(E.pd, "read_csv", return_value=make_raw(5)) as rc:
        out = E.extract(5)
    rc.assert_called_once_with(C.LOCAL_CSV, dtype={"code_postal_ban": str})
    assert len(out) == 5
    assert (C.RAW / "dpe_raw.csv").exists()


@pytest.mark.parametrize("exc", [FileNotFoundError("nope"), pd.errors.ParserError("bad")])
def test_extract_raises_when_no_source(exc):
    with patch.object(E, "from_api", side_effect=E.ExtractionError("down")), \
         patch.object(E.pd, "read_csv", side_effect=exc):
        with pytest.raises(E.ExtractionError, match="Ni API ni CSV local"):
            E.extract(5)


def test_extract_rejects_empty_dataframe():
    with patch.object(E, "from_api", return_value=pd.DataFrame()):
        with pytest.raises(E.ExtractionError, match="invalides"):
            E.extract(5)


def test_extract_rejects_missing_columns():
    df = make_raw(5).drop(columns=["besoin_ecs"])
    with patch.object(E, "from_api", return_value=df):
        with pytest.raises(E.ExtractionError, match="besoin_ecs"):
            E.extract(5)
