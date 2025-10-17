
import os
import joblib
import pandas as pd
import numpy as np
import streamlit as st
import matplotlib.pyplot as plt

st.set_page_config(page_title="Optimisation Énergétique — Prédiction", layout="wide")
st.title("🔮 Optimisation Énergétique — Prédiction & Planification de Production")

# ---------- Load data ----------
DATA_PATHS = [
    "dataset_fusionne_complet_enrichi.csv",
    "dataset_fusionne_complet.csv"
]
df = None
for p in DATA_PATHS:
    if os.path.exists(p):
        df = pd.read_csv(p)
        break

if df is None:
    st.warning("Aucun dataset fusionné trouvé. Placez 'dataset_fusionne_complet_enrichi.csv' ou 'dataset_fusionne_complet.csv' dans le même dossier que cette app.")
    st.stop()

df.columns = df.columns.str.strip()

# Detect columns for region / department
region_cols = [c for c in df.columns if "région" in c.lower() or "region" in c.lower()]
dept_cols   = [c for c in df.columns if "département" in c.lower() or "departement" in c.lower()]

region_col = region_cols[0] if region_cols else None
dept_col   = dept_cols[0] if dept_cols else None

# Ensure numeric
num_cols_needed = ['Consommation totale (MWh)', 'production_totale_MWh', 'ratio_prod_cons', 'diff_prod_cons']
for c in num_cols_needed:
    if c in df.columns:
        df[c] = pd.to_numeric(df[c], errors='coerce')

# ---------- Load models (optional) ----------
def load_model(path):
    return joblib.load(path) if os.path.exists(path) else None

reg_model = load_model("model_reg_rf.joblib") or load_model("modele_production_rf.pkl")  # regression for production
clf_model = load_model("modele_surconsommation_rf.pkl")  # classification (optional)
preproc   = load_model("preprocessing_pipeline.pkl")

with st.expander("ℹ️ Données détectées"):
    st.write("Colonnes régionales :", region_cols)
    st.write("Colonnes département :", dept_cols)

# ---------- User inputs ----------
st.subheader("1) Contexte")
col1, col2, col3 = st.columns(3)
with col1:
    annee = st.number_input("Année cible", min_value=2000, max_value=2100, value=int(df['annee'].max()) if 'annee' in df.columns else 2024, step=1)
with col2:
    region = st.selectbox("Région (optionnel)", sorted(df[region_col].dropna().unique()) if region_col else ["(non disponible)"])
with col3:
    if dept_col:
        departement = st.selectbox("Département (optionnel)", ["(aucun)"] + sorted(df[dept_col].dropna().unique().tolist()))
    else:
        departement = "(aucun)"

st.subheader("2) Hypothèse de consommation & ratio cible")
col4, col5 = st.columns(2)
with col4:
    # Default consumption suggestion based on recent data
    default_conso = float(df.loc[df['annee']==df['annee'].max(), 'Consommation totale (MWh)'].median()) if 'annee' in df.columns else float(df['Consommation totale (MWh)'].median())
    conso = st.number_input("Consommation attendue (MWh)", min_value=0.0, value=default_conso if not np.isnan(default_conso) else 1e6, step=1000.0, help="Projection de demande pour l'année cible.")
with col5:
    ratio_cible = st.slider("Ratio production / consommation visé", 0.80, 1.30, 1.05, 0.01, help=">1.0 = marge de sécurité pour éviter la surconsommation.")

# ---------- Mode: Calcul Direct vs Modèle ML ----------
mode = st.radio("Méthode de calcul", ["🧮 Calcul direct (ratio cible)", "🤖 Modèle ML (régression)"])

# Helper: mix historique par filière (si colonnes présentes)
filiere_cols = [c for c in df.columns if c.startswith('energie_produite_annuelle_') and c.endswith('_mwh')]
def mix_historique(scope_df):
    if not filiere_cols:
        return None
    agg = scope_df[filiere_cols].sum()
    total = agg.sum()
    if total == 0:
        return None
    return (agg / total).sort_values(ascending=False)

# ---------- Calculation ----------
st.subheader("3) Résultat — Production recommandée")

if mode.startswith("🧮"):
    prod_requise = conso * ratio_cible
    st.metric("Production requise (calcul)", f"{prod_requise:,.0f} MWh")

    # Suggest split by filière based on historical mix for selected region/department
    scope = df.copy()
    if region_col:
        scope = scope[scope[region_col] == region]
    if dept_col and departement != "(aucun)":
        scope = scope[scope[dept_col] == departement]

    mix = mix_historique(scope) or mix_historique(df)
    if mix is not None:
        st.write("Répartition recommandée par filière (mix historique) :")
        rep = (mix * prod_requise).round(0).astype(int).rename("MWh").to_frame()
        st.dataframe(rep)
        fig, ax = plt.subplots(figsize=(5,5))
        ax.pie(mix.values, labels=[c.replace('energie_produite_annuelle_','').replace('_enedis_mwh','') for c in mix.index], autopct='%1.1f%%')
        ax.set_title("Mix recommandé par filière")
        st.pyplot(fig)
    else:
        st.info("Mix par filière indisponible dans les données.")

else:
    # ML Regression to predict production needed
    input_row = {
        'Consommation totale (MWh)': conso,
        'annee': int(annee)
    }
    # Add region/dept if pipeline expects them
    if region_col: input_row[region_col] = region
    if dept_col and departement != "(aucun)": input_row[dept_col] = departement

    if reg_model is None:
        st.warning("Aucun modèle de régression trouvé. Placez 'model_reg_rf.joblib' ou 'modele_production_rf.pkl' dans ce dossier. Utilisez le mode 'Calcul direct' en attendant.")
    else:
        try:
            # If saved as Pipeline(preproc + model):
            y_hat = float(reg_model.predict(pd.DataFrame([input_row]))[0])
        except Exception:
            # Try explicit preproc+model pattern
            if preproc is None:
                st.error("Le modèle nécessite un préprocesseur. Placez 'preprocessing_pipeline.pkl' ou sauvegardez un Pipeline complet.")
                y_hat = None
            else:
                Xt = preproc.transform(pd.DataFrame([input_row]))
                y_hat = float(reg_model.predict(Xt)[0])

        if y_hat is not None:
            st.metric("Production requise (modèle ML)", f"{y_hat:,.0f} MWh")
            # Afficher marge par rapport au ratio cible
            delta_ratio = (y_hat / conso) - ratio_cible if conso > 0 else 0.0
            st.write(f"Écart au ratio cible : {delta_ratio:+.3f}")

# ---------- Coût estimatif (optionnel) ----------
st.subheader("4) Analyse financière simplifiée (optionnel)")
colc1, colc2, colc3 = st.columns(3)
with colc1:
    cout_unitaire = st.number_input("Coût unitaire de production (€/MWh)", min_value=0.0, value=65.0, step=1.0)
with colc2:
    penalite_defaut = st.number_input("Pénalité de défaut (€/MWh manquant)", min_value=0.0, value=120.0, step=1.0, help="Coût si la production est inférieure à la consommation (achat spot, pénalités)")
with colc3:
    penalite_surplus = st.number_input("Coût du surplus (€/MWh excédentaire)", min_value=0.0, value=5.0, step=1.0, help="Stockage/perte/revente faible")

prod_cible = conso * ratio_cible if mode.startswith("🧮") else (y_hat if 'y_hat' in locals() and y_hat is not None else None)
if prod_cible is not None:
    manque = max(0.0, conso - prod_cible)
    surplus = max(0.0, prod_cible - conso)
    cout_total = prod_cible * cout_unitaire + manque * penalite_defaut + surplus * penalite_surplus

    st.write(f"**Production cible** : {prod_cible:,.0f} MWh")
    st.write(f"Manque estimé : {manque:,.0f} MWh | Surplus estimé : {surplus:,.0f} MWh")
    st.success(f"**Coût total estimé** : {cout_total:,.0f} €")

# ---------- (Optional) Sanity chart ----------
if {'production_totale_MWh','Consommation totale (MWh)'}.issubset(df.columns):
    with st.expander("Distribution historique (référence)"):
        fig, ax = plt.subplots(figsize=(6,4))
        ax.scatter(df['production_totale_MWh'], df['Consommation totale (MWh)'], s=8, alpha=0.3)
        ax.set_xlabel("Production (MWh)"); ax.set_ylabel("Consommation (MWh)")
        ax.set_title("Historique production vs consommation")
        st.pyplot(fig)
