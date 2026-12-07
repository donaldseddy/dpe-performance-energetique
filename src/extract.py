import logging
import time

import pandas as pd
import requests

import config as C

log = logging.getLogger(__name__)


class ExtractionError(Exception):
    pass


def _get(url, params=None, retries=4, timeout=60):
    for i in range(retries):
        try:
            r = requests.get(url, params=params, timeout=timeout)
            r.raise_for_status()
            return r.json()
        except (requests.RequestException, ValueError) as e:
            wait = 2 ** i
            log.warning("API essai %d/%d échoué (%s), pause %ss", i + 1, retries, e, wait)
            time.sleep(wait)
    raise ExtractionError(f"API injoignable : {url}")


def from_api(max_rows):
    params = {"size": min(C.PAGE_SIZE, max_rows), "qs": C.API_QS, "format": "json",
              "select": ",".join(C.COLUMNS)}
    data = _get(f"{C.API_BASE}/{C.DATASET_ID}/lines", params)
    rows = []
    while True:
        rows += data.get("results", [])
        log.info("API : %d lignes récupérées", len(rows))
        nxt = data.get("next")
        if not nxt or len(rows) >= max_rows:
            break
        data = _get(nxt)
    return pd.DataFrame(rows[:max_rows])


def extract(max_rows=C.MAX_ROWS):
    try:
        df = from_api(max_rows)
        source = "API ADEME"
    except ExtractionError as e:
        log.error("%s -> repli sur le CSV local", e)
        try:
            df = pd.read_csv(C.LOCAL_CSV, dtype={"code_postal_ban": str})
            source = "CSV local"
        except (FileNotFoundError, pd.errors.ParserError) as e2:
            raise ExtractionError(f"Ni API ni CSV local : {e2}") from e2
    missing = set(C.COLUMNS) - set(df.columns)
    if df.empty or missing:
        raise ExtractionError(f"Données invalides (vides ou colonnes absentes : {sorted(missing)})")
    out = C.RAW / "dpe_raw.csv"
    df[C.COLUMNS].to_csv(out, index=False)
    log.info("Extraction OK (%s) : %d lignes -> %s", source, len(df), out)
    return df
