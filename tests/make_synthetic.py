"""Génère un faux dpe_logements.csv (36 colonnes) pour tester le pipeline hors-ligne."""
import numpy as np, pandas as pd, config as C
rng = np.random.default_rng(0); n = 3000
t = rng.choice(["maison", "appartement", "immeuble"], n, p=[.4, .5, .1])
surf = rng.uniform(15, 180, n).round(1)
per = rng.choice(C.ORDRE_PERIODE, n)
q = lambda: rng.choice(C.ORDRE_QUALITE, n)
ubat = rng.uniform(.2, 2.5, n)
bch = surf * ubat * rng.uniform(40, 80, n)
bec = surf * rng.uniform(10, 20, n)
bec = np.where((t == "appartement") & (rng.random(n) < .34), bec * 30, bec)
dep = surf * ubat * 2.2
conso = (60 + 90 * ubat + 0.12 * bch / surf + rng.normal(0, 12, n)).clip(20)
gen = rng.choice(["Chaudière gaz condensation", "PAC air/eau", "Convecteur électrique", "Poêle bois",
                  "Chaudière fioul standard", "Réseau de chaleur"], n)
df = pd.DataFrame({
    C.TARGET: conso, "etiquette_dpe": "D", "conso_chauffage_ep": conso * surf * .8, "conso_ecs_ep": conso * surf * .13,
    "cout_total_5_usages": conso * surf * .1, "numero_dpe": [f"id{i}" for i in range(n)], "statut_geocodage": "ok",
    "type_batiment": t, "periode_construction": per, "annee_construction": np.where(rng.random(n) < .4, np.nan, 1950),
    "surface_habitable_logement": np.where(t == "immeuble", np.nan, surf), "hauteur_sous_plafond": 2.5,
    "nombre_niveau_logement": np.where(t == "immeuble", np.nan, 1), "zone_climatique": rng.choice(["H1a", "H1b", "H2a", "H3"], n),
    "classe_altitude": rng.choice(C.ORDINALES["classe_altitude"], n), "code_postal_ban": "01000", "nom_commune_ban": "X",
    "classe_inertie_batiment": rng.choice(C.ORDINALES["classe_inertie_batiment"], n),
    "qualite_isolation_enveloppe": q(), "qualite_isolation_murs": q(), "qualite_isolation_plancher_bas": q(),
    "qualite_isolation_menuiseries": q(), "indicateur_confort_ete": rng.choice(["bon", "moyen", None], n),
    "type_energie_principale_chauffage": rng.choice(["Électricité", "Gaz naturel", "Fioul domestique"], n),
    "type_generateur_chauffage_principal": gen,
    "type_installation_chauffage": np.where(t == "appartement", rng.choice(["individuel", "collectif"], n), None),
    "type_energie_principale_ecs": rng.choice(["Électricité", "Gaz naturel"], n),
    "type_ventilation": np.where(rng.random(n) < .8, None, "VMC"),
    "ubat_w_par_m2_k": ubat, "besoin_chauffage": bch, "besoin_ecs": bec, "deperditions_enveloppe": dep,
    "deperditions_murs": dep * .4, "deperditions_baies_vitrees": dep * .2, "deperditions_renouvellement_air": dep * .25,
    "apport_solaire_saison_chauffe": np.where(rng.random(n) < .3, bch * 300, bch * .1)})
df.to_csv(C.LOCAL_CSV, index=False)
