from pathlib import Path

ROOT = Path(__file__).parent
RAW = ROOT / "data" / "raw"
PROC = ROOT / "data" / "processed"
MODELS = ROOT / "models"
REPORTS = ROOT / "reports"
LOGS = ROOT / "logs"

for p in (RAW, PROC, MODELS, REPORTS, LOGS):
    p.mkdir(parents=True, exist_ok=True)

# ---------------- Extraction (API ADEME data-fair) : id/filtre à confirmer ----------------
API_BASE = "https://data.ademe.fr/data-fair/api/v1/datasets"
DATASET_ID = "dpe03existant"
API_QS = 'type_batiment:("maison" OR "appartement")'
MAX_ROWS = 100_000
PAGE_SIZE = 10_000
LOCAL_CSV = RAW / "dpe_logements.csv"  # repli si l'API est indisponible

TARGET = "conso_5_usages_par_m2_ep"
# les 36 colonnes du notebook (BLOC3_SEWA_SUJETA)
COLUMNS = [
    TARGET, "etiquette_dpe", "conso_chauffage_ep", "conso_ecs_ep", "cout_total_5_usages",
    "numero_dpe", "statut_geocodage",
    "type_batiment", "periode_construction", "annee_construction", "surface_habitable_logement",
    "hauteur_sous_plafond", "nombre_niveau_logement",
    "zone_climatique", "classe_altitude", "code_postal_ban", "nom_commune_ban",
    "classe_inertie_batiment", "qualite_isolation_enveloppe", "qualite_isolation_murs",
    "qualite_isolation_plancher_bas", "qualite_isolation_menuiseries", "indicateur_confort_ete",
    "type_energie_principale_chauffage", "type_generateur_chauffage_principal",
    "type_installation_chauffage", "type_energie_principale_ecs", "type_ventilation",
    "ubat_w_par_m2_k", "besoin_chauffage", "besoin_ecs", "deperditions_enveloppe",
    "deperditions_murs", "deperditions_baies_vitrees", "deperditions_renouvellement_air",
    "apport_solaire_saison_chauffe",
]
NUM_COLS = [
    TARGET, "conso_chauffage_ep", "conso_ecs_ep", "cout_total_5_usages", "annee_construction",
    "surface_habitable_logement", "hauteur_sous_plafond", "nombre_niveau_logement", "ubat_w_par_m2_k",
    "besoin_chauffage", "besoin_ecs", "deperditions_enveloppe", "deperditions_murs",
    "deperditions_baies_vitrees", "deperditions_renouvellement_air", "apport_solaire_saison_chauffe",
]

# ---------------- Clean (notebook §2) ----------------
FUITE = ["etiquette_dpe", "conso_chauffage_ep", "conso_ecs_ep", "cout_total_5_usages"]
SURFACE_MIN, UBAT_MIN, UBAT_MAX, TARGET_MAX = 9, 0.1, 5, 1000
HSP_RANGE, NIVEAUX_MAX, SOLAIRE_RATIO_MAX = (2, 5), 4, 5

# ---------------- Features (notebook §2.4 / 2.6) ----------------
ABSOLUES = ["besoin_chauffage", "besoin_ecs", "deperditions_enveloppe", "apport_solaire_saison_chauffe"]
ECHELLE_IMMEUBLE_ECS_M2 = 60
A_SUPPRIMER = [
    "numero_dpe", "statut_geocodage", "code_postal_ban", "nom_commune_ban", "annee_construction",
    "type_ventilation", "type_generateur_chauffage_principal", "besoin_chauffage", "besoin_ecs",
    "deperditions_enveloppe", "deperditions_murs", "deperditions_baies_vitrees",
    "deperditions_renouvellement_air", "apport_solaire_saison_chauffe",
]
# colonnes brutes non saisies dans l'app / non nécessaires à l'inférence
NON_INPUTS = [TARGET, "numero_dpe", "statut_geocodage", "code_postal_ban", "nom_commune_ban",
              "annee_construction", "type_ventilation"]

ORDRE_PERIODE = ["avant 1948", "1948-1974", "1975-1977", "1978-1982", "1983-1988", "1989-2000",
                 "2001-2005", "2006-2012", "2013-2021", "après 2021"]
ORDRE_QUALITE = ["insuffisante", "moyenne", "bonne", "très bonne"]
ORDINALES = {
    "periode_construction": ORDRE_PERIODE,
    "qualite_isolation_enveloppe": ORDRE_QUALITE, "qualite_isolation_murs": ORDRE_QUALITE,
    "qualite_isolation_plancher_bas": ORDRE_QUALITE, "qualite_isolation_menuiseries": ORDRE_QUALITE,
    "classe_inertie_batiment": ["Légère", "Moyenne", "Lourde", "Très lourde"],
    "classe_altitude": ["inférieur à 400m", "400-800m", "supérieur à 800m"],
    "zone_principale": ["H1", "H2", "H3"],
}
NOMINALES = ["type_batiment", "zone_climatique", "type_energie_principale_chauffage",
             "type_installation_chauffage", "type_energie_principale_ecs", "famille_generateur",
             "indicateur_confort_ete"]

# ---------------- Train (notebook §3-4) ----------------
TEST_SIZE, SEED, CV_FOLDS = 0.2, 42, 5
CLASS_BINS = [70, 110, 180, 250, 330, 420]
N_ITER_TUNE = 30
SHAP_SAMPLE = 200
MLFLOW_URI = f"sqlite:///{ROOT / 'mlflow.db'}"
EXPERIMENT = "dpe-conso-m2"

