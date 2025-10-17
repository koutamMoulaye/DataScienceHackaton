import os
import joblib
import pandas as pd
import numpy as np
import streamlit as st

# -------------------------------------------------------------------
# CONFIG
# -------------------------------------------------------------------
st.set_page_config(page_title="Optimisation Énergétique — Prédiction", layout="wide")
st.title("Optimisation Énergétique — Prédiction & Planification de Production")

# -------------------------------------------------------------------
# DATA
# -------------------------------------------------------------------
DATA_PATHS = ["C:\\Users\\mlkou\\Desktop\\dataScienceHackaton\\data\\dataset_fusionne_complet_enrichi.csv", "C:\\Users\\mlkou\\Desktop\\dataScienceHackaton\\data\\dataset_fusionne_complet.csv"]
df = None
for p in DATA_PATHS:
    if os.path.exists(p):
        df = pd.read_csv(p)
        break
if df is None:
    st.error("Dataset manquant (attendus : dataset_fusionne_complet_enrichi.csv ou dataset_fusionne_complet.csv).")
    st.stop()

df.columns = df.columns.str.strip()
for c in ["Consommation totale (MWh)", "production_totale_MWh"]:
    if c in df.columns:
        df[c] = pd.to_numeric(df[c], errors="coerce")

# -------------------------------------------------------------------
# DETECTION COLONNES (code / libellé)
# -------------------------------------------------------------------
def pick_first(cols, candidates):
    for c in candidates:
        if c in cols:
            return c
    return None

cols = df.columns.tolist()

# Région
region_code_col = pick_first(cols, ["Code région", "code_region"])
region_name_col = pick_first(cols, ["Libellé région", "Libellé Région", "nom_region", "region"])

# Département (note : plusieurs variantes possibles dans ton modèle)
dept_code_cols = [c for c in ["code_departement", "Code département", "Code departement"] if c in cols]
dept_name_cols = [c for c in ["Libellé département", "nom_departement", "nom_departement_x", "nom_departement_y", "departement"] if c in cols]

dept_code_col = dept_code_cols[0] if dept_code_cols else None
dept_name_col = dept_name_cols[0] if dept_name_cols else None

# Mappings code -> libellé
regions_map = {}
if region_code_col and region_name_col:
    tmp = df[[region_code_col, region_name_col]].dropna().drop_duplicates()
    regions_map = dict(zip(tmp[region_code_col], tmp[region_name_col]))

depts_map = {}
if dept_code_col and dept_name_col:
    tmp = df[[dept_code_col, dept_name_col]].dropna().drop_duplicates()
    depts_map = dict(zip(tmp[dept_code_col], tmp[dept_name_col]))

# -------------------------------------------------------------------
# MODEL (pipeline complet préproc+modèle)
# -------------------------------------------------------------------
reg_model = joblib.load("model_reg_rf.joblib") if os.path.exists("model_reg_rf.joblib") else None

# -------------------------------------------------------------------
# UI — CONTEXTE
# -------------------------------------------------------------------
st.subheader("1) Contexte")
c1, c2, c3 = st.columns(3)

with c1:
    default_year = int(df["annee"].max()) if "annee" in df.columns else 2024
    annee = st.number_input("Année cible", min_value=2000, max_value=2100, value=default_year, step=1)

with c2:
    # Sélection région (affiche libellé, valeur = code si dispo)
    if region_code_col:
        region_codes = sorted(df[region_code_col].dropna().unique().tolist())
        region_sel_code = st.selectbox(
            "Région",
            options=region_codes,
            format_func=lambda code: regions_map.get(code, str(code)) if regions_map else str(code)
        )
        region_sel_name = regions_map.get(region_sel_code, None) if regions_map else None
    elif region_name_col:
        region_names = sorted(df[region_name_col].dropna().unique().tolist())
        region_sel_name = st.selectbox("Région", options=region_names)
        region_sel_code = None
    else:
        region_sel_code, region_sel_name = None, None
        st.info("Région non disponible.")

with c3:
    # Départements filtrés par région (optionnel)
    if dept_code_col:
        if region_code_col and region_sel_code is not None:
            tmp = df[[dept_code_col, region_code_col]].dropna().drop_duplicates()
            dept_codes_filtered = sorted(tmp.loc[tmp[region_code_col] == region_sel_code, dept_code_col].unique().tolist())
        elif region_name_col and region_sel_name is not None:
            tmp = df[[dept_code_col, region_name_col]].dropna().drop_duplicates()
            dept_codes_filtered = sorted(tmp.loc[tmp[region_name_col] == region_sel_name, dept_code_col].unique().tolist())
        else:
            dept_codes_filtered = sorted(df[dept_code_col].dropna().unique().tolist())

        dept_code_selected = st.selectbox(
            "Département (optionnel)",
            options=["(aucun)"] + dept_codes_filtered,
            format_func=lambda code: depts_map.get(code, "(aucun)") if code != "(aucun)" else "(aucun)"
        )
        # Déterminer libellé correspondant si choisi
        dept_name_selected = depts_map.get(dept_code_selected, None) if dept_code_selected not in [None, "(aucun)"] else None

    elif dept_name_col:
        if region_name_col and region_sel_name is not None:
            tmp = df[[dept_name_col, region_name_col]].dropna().drop_duplicates()
            dept_names_filtered = sorted(tmp.loc[tmp[region_name_col] == region_sel_name, dept_name_col].unique().tolist())
        else:
            dept_names_filtered = sorted(df[dept_name_col].dropna().unique().tolist())
        dept_name_selected = st.selectbox("Département (optionnel)", options=["(aucun)"] + dept_names_filtered)
        dept_code_selected = None
        if dept_name_selected == "(aucun)":
            dept_name_selected = None
    else:
        dept_code_selected, dept_name_selected = None, None
        st.info("Département non disponible.")

# -------------------------------------------------------------------
# UI — CONSOMMATION & METHODE
# -------------------------------------------------------------------
st.subheader("2) Hypothèse de consommation & méthode")
c4, c5 = st.columns(2)

with c4:
    if "annee" in df.columns:
        default_conso = float(df.loc[df["annee"] == df["annee"].max(), "Consommation totale (MWh)"].median())
    else:
        default_conso = float(df["Consommation totale (MWh)"].median())
    if np.isnan(default_conso):
        default_conso = 1_000_000.0
    conso = st.number_input("Consommation attendue (MWh)", min_value=0.0, value=default_conso, step=1000.0)

with c5:
    mode = st.radio("Méthode", ["🧮 Calcul direct (ratio cible)", "🤖 Modèle ML (régression)"], horizontal=True)

# -------------------------------------------------------------------
# OUTILS
# -------------------------------------------------------------------
filiere_cols = [c for c in df.columns if c.startswith("energie_produite_annuelle_") and c.endswith("_mwh")]

def mix_historique(scope_df: pd.DataFrame):
    if not filiere_cols:
        return None
    agg = scope_df[filiere_cols].sum()
    tot = float(agg.sum())
    if tot <= 0:
        return None
    return (agg / tot).sort_values(ascending=False)

# -------------------------------------------------------------------
# CALCULS / PREDICTIONS
# -------------------------------------------------------------------
st.subheader("3) Résultat — Production recommandée")
production_requise = None

if mode.startswith("🧮"):
    ratio_cible = st.slider("Ratio production / consommation visé", 0.80, 1.30, 1.05, 0.01)
    production_requise = conso * ratio_cible
    st.metric("Production requise (calcul)", f"{production_requise:,.0f} MWh")

elif mode.startswith("🤖"):
    if reg_model is None:
        st.warning("Modèle ML absent (model_reg_rf.joblib). Utilisez le mode 'Calcul direct'.")
    else:
        # IMPORTANT : inclure TOUTES les colonnes que le pipeline pourrait attendre.
        # Si non renseigné (département optionnel), on met np.nan pour laisser l'imputer gérer.
        input_row = {
            "Consommation totale (MWh)": conso,
            "annee": int(annee)
        }

        # Région : envoyer code ET/OU libellé si présents dans le dataset
        if region_code_col:
            input_row[region_code_col] = region_sel_code if region_sel_code is not None else np.nan
        if region_name_col:
            input_row[region_name_col] = region_sel_name if region_sel_name is not None else np.nan

        # Département : toujours inclure (avec NaN si "(aucun)")
        for col in dept_code_cols:
            input_row[col] = np.nan
        for col in dept_name_cols:
            input_row[col] = np.nan

        if dept_code_selected not in [None, "(aucun)"]:
            if dept_code_col:
                input_row[dept_code_col] = dept_code_selected
            if dept_name_col:
                input_row[dept_name_col] = depts_map.get(dept_code_selected, np.nan)
        elif dept_name_col and 'dept_name_selected' in locals() and dept_name_selected is not None:
            input_row[dept_name_col] = dept_name_selected  # cas où on n'a que le libellé

        try:
            production_requise = float(reg_model.predict(pd.DataFrame([input_row]))[0])
            st.metric("Production requise (modèle ML)", f"{production_requise:,.0f} MWh")
        except Exception as e:
            st.error(f"Le modèle chargé ne correspond pas aux features fournis. Détail : {e}")
            production_requise = None

# -------------------------------------------------------------------
# MIX PAR FILIÈRE (sans 'or' sur Series)
# -------------------------------------------------------------------
if production_requise is not None:
    scope = df.copy()

    # Filtre région
    if region_code_col and region_sel_code is not None:
        scope = scope[scope[region_code_col] == region_sel_code]
    elif region_name_col and region_sel_name is not None:
        scope = scope[scope[region_name_col] == region_sel_name]

    # Filtre département
    if dept_code_col and dept_code_selected not in [None, "(aucun)"]:
        scope = scope[scope[dept_code_col] == dept_code_selected]
    elif dept_name_col and 'dept_name_selected' in locals() and dept_name_selected is not None:
        scope = scope[scope[dept_name_col] == dept_name_selected]

    mix = mix_historique(scope)
    if mix is None:
        mix = mix_historique(df)

    if mix is not None:
        st.write("Répartition recommandée par filière (mix historique appliqué à la production requise) :")
        rep = (mix * production_requise).round(0).astype(int).rename("MWh").to_frame()
        rep.index = [c.replace("energie_produite_annuelle_", "").replace("_enedis_mwh", "") for c in rep.index]
        st.dataframe(rep)
    else:
        st.info("Mix par filière indisponible.")
