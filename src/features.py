import logging

import numpy as np
import pandas as pd

import config as C

log = logging.getLogger(__name__)


def famille_generateur(s):
    if pd.isna(s):
        return "Non renseigné"
    s = s.lower()
    if "pac" in s or "pompe" in s: return "Pompe à chaleur"
    if "réseau" in s or "multi bâtiment" in s: return "Réseau de chaleur"
    if "chaudière" in s and ("gaz" in s or "gpl" in s):
        if "condensation" in s: return "Chaudière gaz condensation"
        if "basse température" in s: return "Chaudière gaz basse température"
        return "Chaudière gaz standard/classique"
    if "fioul" in s or "charbon" in s: return "Chaudière/poêle fioul-charbon"
    if "chaudière bois" in s: return "Chaudière bois"
    if any(k in s for k in ["poêle", "insert", "foyer", "cuisinière", "bois"]): return "Poêle/insert bois"
    if "accumulation" in s: return "Électrique à accumulation"
    if any(k in s for k in ["électrique", "joule", "convecteur", "radiateur électrique"]): return "Effet Joule direct"
    if "gaz" in s: return "Chauffage gaz autonome"
    return "Autre"


def transform(df: pd.DataFrame) -> pd.DataFrame:
    """Feature engineering du notebook §2.4-2.6 ; utilisé à l'entraînement ET à l'inférence."""
    df = df.copy()
    for c in df.columns:
        if not pd.api.types.is_numeric_dtype(df[c]):
            df[c] = df[c].astype("object").where(df[c].notna(), np.nan)
    # manquant structurel : une maison a une installation individuelle
    df["type_installation_chauffage"] = df["type_installation_chauffage"].astype("object")
    df.loc[df["type_batiment"] == "maison", "type_installation_chauffage"] = "individuel"

    surf = df["surface_habitable_logement"].replace(0, np.nan)
    df["echelle_immeuble"] = ((df["type_batiment"] == "appartement")
                              & (df["besoin_ecs"] / surf > C.ECHELLE_IMMEUBLE_ECS_M2)).astype(int)
    ok = df["echelle_immeuble"] == 0
    for c in C.ABSOLUES:
        df[c + "_m2"] = np.where(ok, df[c] / surf, np.nan)
    dep = df["deperditions_enveloppe"].replace(0, np.nan)
    df["part_dep_murs"] = df["deperditions_murs"] / dep
    df["part_dep_baies"] = df["deperditions_baies_vitrees"] / dep
    df["part_dep_air"] = df["deperditions_renouvellement_air"] / dep
    df["ratio_besoin_ch_ecs"] = df["besoin_chauffage"] / df["besoin_ecs"].replace(0, np.nan)
    df["besoin_ch_par_dep"] = df["besoin_chauffage"] / dep
    df["ratio_apport_besoin"] = df["apport_solaire_saison_chauffe"] / df["besoin_chauffage"].replace(0, np.nan)
    derived = [c for c in df.columns if c.endswith("_m2") or c.startswith(("part_dep", "ratio_", "besoin_ch_par"))]
    df[derived] = df[derived].replace([np.inf, -np.inf], np.nan)

    df["zone_principale"] = df["zone_climatique"].astype(object).str[:2]
    df["famille_generateur"] = df["type_generateur_chauffage_principal"].map(famille_generateur)
    return df.drop(columns=C.A_SUPPRIMER + C.FUITE, errors="ignore")


def orig_col(name: str) -> str:
    """Nom de colonne d'origine d'une feature issue du préprocesseur (pour regrouper les SHAP)."""
    base = name.split("__", 1)[-1].replace("missingindicator_", "")
    for c in sorted(C.NOMINALES, key=len, reverse=True):
        if base == c or base.startswith(c + "_"):
            return c
    return base


def run_transform(df: pd.DataFrame) -> pd.DataFrame:
    out = transform(df)
    out.to_parquet(C.PROC / "features.parquet", index=False)
    log.info("Transform : %d lignes, %d colonnes", *out.shape)
    return out
