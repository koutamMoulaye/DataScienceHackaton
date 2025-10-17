# ⚡ DataScience Hackathon — Optimisation Énergétique

## 🎯 Objectif
Anticiper la **production énergétique régionale** à partir de la **consommation prévue**, 
afin d’aider à la **planification du mix énergétique** à moyen et long terme.

---

## 🧩 Structure du projet

app.py → Application Streamlit principale
model_reg_rf.joblib → Modèle Random Forest de prédiction
data/ → Données fusionnées et enrichies
notebooks/ → Analyse exploratoire et machine learning
presentation/ → Slides et documents de présentation


---

## 🧠 Modèle Machine Learning
- **Type** : RandomForestRegressor  
- **Entrées** : année, région, département, consommation totale (MWh)  
- **Sortie** : production totale (MWh) estimée  
- **Outil** : scikit-learn (pipeline avec preprocessing inclus)

---

## 💻 Application Streamlit
L’application permet :
1. De choisir une **année, région et département**
2. De saisir une **consommation attendue**
3. De calculer la **production requise**
4. De visualiser la **répartition par filière énergétique**

Lancer localement :
```bash
streamlit run app.py
