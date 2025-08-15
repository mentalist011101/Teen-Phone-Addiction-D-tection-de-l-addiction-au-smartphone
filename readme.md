# Projet Teen Phone Addiction – Détection de l’addiction au smartphone
##🎯 Objectif du projet

Détecter le niveau d’addiction au smartphone chez les adolescents à partir de leurs habitudes d’utilisation, sommeil, temps passé sur les applications, réseaux sociaux et jeux.

Public cible : Psychologues, éducateurs, parents, chercheurs en sciences comportementales.

Sortie attendue : Prédiction du niveau d’addiction (0 à 10) via un modèle ML + interface Streamlit interactive.

Technologies : Python, pandas, scikit-learn, XGBoost/RandomForest, SHAP, Streamlit.

Contraintes : Respect de la vie privée, pipeline robuste et modulable pour de nouvelles données, métriques R² ≥ 0.85.

## Structure du projet
Project_TeenPhoneAddiction/
│
├─ data/
│   ├─ teen_phone_addiction.csv        # Dataset original
│   └─ data_clean.csv                  # Dataset pré-traité
│
├─ models/
│   └─ addiction_model.pkl             # Pipeline ML sauvegardé
│
├─ notebooks/
│   └─ Teen_Addiction_EDA_ML.ipynb    # Notebook complet EDA, preprocessing, ML
│
├─ src/
│   └─ utils.py                        # Fonctions utilitaires (préprocessing, prediction)
│
├─ app.py                              # Streamlit interactive app
└─ README.md

## 🛠 Pipeline Machine Learning

* Chargement et nettoyage des données

* Gestion des valeurs manquantes et outliers

* Encoding des variables catégorielles (OneHotEncoder)

* Scaling des variables numériques (StandardScaler)

## Modélisation

* Modèles testés : RandomForestRegressor, GradientBoostingRegressor, Ridge

* Optimisation des hyperparamètres via GridSearchCV

* Sélection du meilleur modèle basé sur R² et RMSE

* Feature Importance & Explainability

* Analyse des variables influentes via SHAP

* Visualisation pour comprendre les facteurs de l’addiction

## Pipeline final

* Pipeline complet sauvegardé (.pkl) pour prédiction avec Streamlit ou autre interface

* Fonction predict_addiction(input_dict) pour des prédictions en direct

## 🚀 Lancer l’application Streamlit

Installer les dépendances :

pip install pandas numpy scikit-learn shap streamlit joblib


Lancer l’app :

streamlit run app.py


Remplir les informations principales (âge, sexe, grade scolaire, utilisation du téléphone, etc.)

Cliquer sur Prédire le niveau d’addiction pour obtenir un score entre 0 et 10.

## 💡 Fonctionnalités clés

Interface simple et intuitive avec sliders et dropdowns.

Prédiction entière et limitée entre 0 et 10.

Pipeline robuste et modulable pour gérer de nouvelles données ou colonnes supplémentaires.

Possibilité de réentrainer facilement le modèle avec de nouvelles données via le notebook.

## 📊 Insights et apprentissage

Analyse des features importantes (SHAP) pour identifier les facteurs majeurs de l’addiction :

Daily_Usage_Hours

Sleep_Hours

Time_on_Social_Media

Phone_Checks_Per_Day


## 🔧 Technologies utilisées

Python : Pandas, NumPy

Machine Learning : scikit-learn, XGBoost, SHAP

Déploiement Web : Streamlit

Sauvegarde modèle : Joblib
