import logging

import pandas as pd

import config as C

log = logging.getLogger(__name__)


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """ Nettoyage initial des données brutes : colonnes, types, doublons, valeurs absurdes, conversion numérique."""

    missing = set(C.COLUMNS) - set(df.columns)
    if missing:
        raise ValueError(f"Colonnes manquantes : {sorted(missing)}")
    n0 = len(df)
    df = df[C.COLUMNS].copy()
    df["type_batiment"] = df["type_batiment"].astype(str).str.lower()
    for c in C.NUM_COLS:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    # 2.1 périmètre logements + retrait des fuites de la cible
    df = df[df["type_batiment"].isin(["maison", "appartement"])]
    df = df[df[C.TARGET] > 0]  # garde-fou (log(y) plus loin)
    df = df.drop(columns=C.FUITE)

    # 2.2 doublons "cachés" (identiques hors numero_dpe)
    n1 = len(df)
    df = df.drop_duplicates(subset=[c for c in df.columns if c != "numero_dpe"], keep="first")
    log.info("Doublons supprimés : %d", n1 - len(df))

    # 2.3 valeurs absurdes : suppression
    bad = ((df["surface_habitable_logement"] < C.SURFACE_MIN)
           | (df["ubat_w_par_m2_k"] < C.UBAT_MIN) | (df["ubat_w_par_m2_k"] > C.UBAT_MAX)
           | (df[C.TARGET] > C.TARGET_MAX))
    log.info("Valeurs absurdes supprimées : %d", bad.sum())
    df = df[~bad].copy()
    # neutralisation (NaN) et correction d'unité (Wh -> kWh)
    lo, hi = C.HSP_RANGE
    df.loc[~df["hauteur_sous_plafond"].between(lo, hi), "hauteur_sous_plafond"] = float("nan")
    df.loc[df["nombre_niveau_logement"] > C.NIVEAUX_MAX, "nombre_niveau_logement"] = float("nan")
    sol = df["apport_solaire_saison_chauffe"] > C.SOLAIRE_RATIO_MAX * df["besoin_chauffage"]
    df.loc[sol, "apport_solaire_saison_chauffe"] /= 1000
    log.info("Apport solaire corrigé (/1000) : %d lignes", sol.sum())

    df = df.reset_index(drop=True)
    for c in df.select_dtypes("object"):
        df[c] = df[c].astype("string")
    df.to_parquet(C.PROC / "clean.parquet", index=False)
    log.info("Clean : %d -> %d lignes", n0, len(df))
    return df
