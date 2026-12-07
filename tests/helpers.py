"""Fabriques de petits DataFrames pour les tests (aucune dépendance au réseau ni au disque)."""
import numpy as np
import pandas as pd

import config as C


def make_raw(n=12, seed=0):
    """DataFrame brut à 36 colonnes, valeurs valides, lignes toutes distinctes."""
    rng = np.random.default_rng(seed)
    surf = rng.uniform(20, 150, n).round(1)
    ubat = rng.uniform(0.3, 2.5, n)
    bch = surf * ubat * rng.uniform(40, 80, n)
    bec = surf * rng.uniform(10, 20, n)
    dep = surf * ubat * 2.2
    conso = 60 + 90 * ubat + rng.normal(0, 10, n)
    qual = lambda: rng.choice(C.ORDRE_QUALITE, n)
    return pd.DataFrame({
        C.TARGET: conso, "etiquette_dpe": "D", "conso_chauffage_ep": conso * surf * .8,
        "conso_ecs_ep": conso * surf * .13, "cout_total_5_usages": conso * surf * .1,
        "numero_dpe": [f"id{i}" for i in range(n)], "statut_geocodage": "ok",
        "type_batiment": np.where(np.arange(n) % 2 == 0, "maison", "appartement"),
        "periode_construction": rng.choice(C.ORDRE_PERIODE, n), "annee_construction": 1950.0,
        "surface_habitable_logement": surf, "hauteur_sous_plafond": 2.5, "nombre_niveau_logement": 1.0,
        "zone_climatique": rng.choice(["H1a", "H2b", "H3"], n),
        "classe_altitude": rng.choice(C.ORDINALES["classe_altitude"], n),
        "code_postal_ban": "01000", "nom_commune_ban": "X",
        "classe_inertie_batiment": rng.choice(C.ORDINALES["classe_inertie_batiment"], n),
        "qualite_isolation_enveloppe": qual(), "qualite_isolation_murs": qual(),
        "qualite_isolation_plancher_bas": qual(), "qualite_isolation_menuiseries": qual(),
        "indicateur_confort_ete": "bon",
        "type_energie_principale_chauffage": "Gaz naturel",
        "type_generateur_chauffage_principal": "Chaudière gaz condensation",
        "type_installation_chauffage": "collectif", "type_energie_principale_ecs": "Gaz naturel",
        "type_ventilation": "VMC", "ubat_w_par_m2_k": ubat, "besoin_chauffage": bch, "besoin_ecs": bec,
        "deperditions_enveloppe": dep, "deperditions_murs": dep * .4,
        "deperditions_baies_vitrees": dep * .2, "deperditions_renouvellement_air": dep * .25,
        "apport_solaire_saison_chauffe": bch * 0.1,
    })


def make_clean(n=6, seed=0):
    """Équivalent d'un DataFrame après clean (sans les colonnes de fuite)."""
    return make_raw(n, seed).drop(columns=C.FUITE)


def make_features(n=120, seed=0):
    """DataFrame au format de features.parquet (cible + features déjà construites)."""
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({
        C.TARGET: rng.uniform(40, 500, n),
        "surface_habitable_logement": rng.uniform(20, 150, n),
        "besoin_chauffage_m2": rng.uniform(20, 300, n),
        "ubat_w_par_m2_k": rng.uniform(0.3, 2.5, n),
    })
    for col, cats in C.ORDINALES.items():
        df[col] = rng.choice(cats, n)
    for col in C.NOMINALES:
        df[col] = rng.choice(["a", "b", "c"], n)
    df.loc[:5, "besoin_chauffage_m2"] = np.nan
    return df
