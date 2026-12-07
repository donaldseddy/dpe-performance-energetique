import json

import pandas as pd
import streamlit as st

import config as C
from src.inference import explain_one, load, predict

st.set_page_config(page_title="DPE – conso énergétique", layout="wide")
st.title("Prédiction de consommation DPE (kWh/m²/an)")


@st.cache_resource
def _load():
    return load()


try:
    model, schema = _load()
except FileNotFoundError:
    st.error("Aucun modèle trouvé. Lance d'abord : python run.py")
    st.stop()

GROUPS = {
    "Logement": ["type_batiment", "periode_construction", "surface_habitable_logement", "hauteur_sous_plafond",
                 "nombre_niveau_logement", "zone_climatique", "classe_altitude"],
    "Enveloppe": ["classe_inertie_batiment", "qualite_isolation_enveloppe", "qualite_isolation_murs",
                  "qualite_isolation_plancher_bas", "qualite_isolation_menuiseries", "indicateur_confort_ete",
                  "ubat_w_par_m2_k"],
    "Systèmes": ["type_energie_principale_chauffage", "type_generateur_chauffage_principal",
                 "type_installation_chauffage", "type_energie_principale_ecs"],
    "Grandeurs thermiques (visite technique, kWh/an ou W/K)": [
        "besoin_chauffage", "besoin_ecs", "deperditions_enveloppe", "deperditions_murs",
        "deperditions_baies_vitrees", "deperditions_renouvellement_air", "apport_solaire_saison_chauffe"],
}

tab1, tab2, tab3 = st.tabs(["Prédire", "Modèles", "Explicabilité"])

with tab1:
    rec = {}
    for title, fields in GROUPS.items():
        with st.expander(title, expanded=not title.startswith("Grandeurs")):
            cols = st.columns(3)
            for i, f in enumerate([f for f in fields if f in schema["input_features"]]):
                with cols[i % 3]:
                    if f in schema["num"]:
                        s = schema["num"][f]
                        rec[f] = st.number_input(f, value=s["median"], min_value=s["min"], max_value=s["max"])
                    else:
                        rec[f] = st.selectbox(f, schema["cat"][f])
    if st.button("Prédire", type="primary"):
        r = predict([rec], model, schema).iloc[0]
        c1, c2 = st.columns(2)
        c1.metric("Consommation estimée", f"{r.conso_kwh_m2_an:.0f} kWh/m²/an")
        c2.metric("Classe énergie (hors critère GES)", r.classe)
        try:
            contrib, base = explain_one(rec, model, schema)
            st.caption(f"Contribution de chaque variable (SHAP, kWh/m²/an) autour de la valeur moyenne ≈ {base:.0f}")
            st.bar_chart(contrib.head(12))
        except Exception as e:  # l'explication ne doit jamais bloquer la prédiction
            st.warning(f"Explication indisponible : {e}")

with tab2:
    st.caption(f"Meilleur modèle (CV) : **{schema['best_model']}**")
    st.dataframe(pd.read_csv(C.REPORTS / "metrics.csv", index_col=0).round(3))
    st.subheader("Erreur par classe énergie (test)")
    st.dataframe(pd.read_csv(C.REPORTS / "par_classe.csv", index_col=0))
    st.image(str(C.REPORTS / "residus.png"))
    st.caption("Runs détaillés : `mlflow ui --backend-store-uri sqlite:///mlflow.db`")

with tab3:
    st.image(str(C.REPORTS / "shap_summary.png"))
    st.subheader("Importance globale (variables d'origine)")
    st.bar_chart(pd.read_csv(C.REPORTS / "shap_importance.csv", index_col=0).head(15))
