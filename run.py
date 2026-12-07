import argparse
import logging
import sys

import pandas as pd

import config as C
from src.clean import clean
from src.extract import ExtractionError, extract
from src.features import run_transform
from src.train import train
import time
from logging.handlers import RotatingFileHandler

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s | %(message)s")
STEPS = ["extract", "clean", "transform", "train"]

def setup_logging():
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(name)s | %(message)s")
    fichier = RotatingFileHandler(C.LOGS / "pipeline.log", maxBytes=5_000_000,
                                  backupCount=3, encoding="utf-8")
    console = logging.StreamHandler()
    root = logging.getLogger()
    for h in root.handlers[:]:      # retire les handlers déjà présents
        root.removeHandler(h)
    for h in (fichier, console):
        h.setFormatter(fmt)
        root.addHandler(h)
    root.setLevel(logging.INFO)
    logging.captureWarnings(True)
    logging.getLogger("run").info("Fichier de log : %s", C.LOGS / "pipeline.log")


setup_logging()
log = logging.getLogger("run")

def main():
    ap = argparse.ArgumentParser(description="Pipeline DPE : extract > clean > transform > train")
    ap.add_argument("--steps", default=",".join(STEPS), help="ex: clean,transform,train")
    ap.add_argument("--max-rows", type=int, default=C.MAX_ROWS)
    ap.add_argument("--no-tune", action="store_true", help="saute Ridge grid + HistGB randomized search")
    ap.add_argument("--n-iter", type=int, default=C.N_ITER_TUNE)
    a = ap.parse_args()
    steps = a.steps.split(",")
    t0 = time.perf_counter()
    log.info("Démarrage | steps=%s | max_rows=%s | tune=%s", steps, a.max_rows, not a.no_tune)

    try:
        if "extract" in steps:
            extract(a.max_rows)
        if "clean" in steps:
            clean(pd.read_csv(C.RAW / "dpe_raw.csv", low_memory=False))
        if "transform" in steps:
            run_transform(pd.read_parquet(C.PROC / "clean.parquet"))
        if "train" in steps:
            log.info("Démarrage entraînement | tune=%s | n_iter=%s", not a.no_tune, a.n_iter)
            print(train(tune=not a.no_tune, n_iter=a.n_iter).round(3).to_string())

        log.info("Pipeline terminé en %.0f s", time.perf_counter() - t0)

    except (ExtractionError, FileNotFoundError, KeyError, ValueError) as e:
        log.exception("Pipeline interrompu : %s", e)
        sys.exit(1)


if __name__ == "__main__":
    main()
