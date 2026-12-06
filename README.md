# Flood Risk Prediction with MLflow

## Prédiction du risque d'inondation à partir de données météorologiques, hydrologiques et environnementales

---

## 1. Présentation du projet

### 1.1 Problématique

Les inondations représentent un risque naturel majeur pouvant entraîner des pertes humaines, des dégâts matériels et des perturbations économiques et environnementales.

La prévention de ces événements nécessite l'analyse de plusieurs facteurs météorologiques, hydrologiques et environnementaux, tels que les précipitations, le niveau de l'eau, le débit des rivières, l'humidité, l'altitude et les caractéristiques du sol.

L'objectif de ce projet est de développer une solution de Machine Learning capable de prédire la survenue d'une inondation à partir de ces différentes variables.

Le projet intègre également **MLflow** afin d'assurer le suivi des expériences, la comparaison des modèles, l'enregistrement des métriques et la gestion des modèles entraînés.

### 1.2 Objectifs

Les principaux objectifs sont :

- Explorer et comprendre les données relatives aux inondations.
- Identifier les variables pouvant contribuer à la prédiction.
- Nettoyer et préparer les données pour l'entraînement.
- Réaliser le feature engineering.
- Entraîner plusieurs algorithmes de Machine Learning.
- Optimiser les hyperparamètres des modèles.
- Évaluer et comparer les performances.
- Suivre les expériences avec MLflow.
- Enregistrer et gérer le meilleur modèle.
- Effectuer de nouvelles prédictions à partir du modèle sauvegardé.

---

## 2. Dataset

### 2.1 Source des données

Le projet utilise un dataset consacré au risque d'inondation en Inde.

**Nom du fichier :** `flood_risk_dataset_india.csv`

**Source :** [Kaggle – Flood Risk Dataset India](https://www.kaggle.com/)

Le dataset contient des informations météorologiques, hydrologiques, géographiques et environnementales.

### 2.2 Variables utilisées

Les principales variables disponibles sont :

| Variable | Description |
|---|---|
| Rainfall | Quantité de précipitations |
| Temperature | Température |
| Humidity | Humidité |
| River Discharge | Débit de la rivière |
| Water Level | Niveau de l'eau |
| Elevation | Altitude |
| Population Density | Densité de population |
| Infrastructure | Présence d'infrastructures |
| Land Cover | Type de couverture terrestre |
| Soil Type | Type de sol |
| Historical Floods | Historique des inondations |
| Latitude | Latitude géographique |
| Longitude | Longitude géographique |
| Flood Occurred | Variable cible |

### 2.3 Variable cible

La variable cible est :

`Flood Occurred`

Elle représente la présence ou l'absence d'une inondation.

- `0` : aucune inondation.
- `1` : inondation.

Le problème est donc traité comme une tâche de **classification binaire supervisée**.

---

## 3. Installation

### 3.1 Prérequis

Pour exécuter le projet, il est nécessaire d'avoir :

- Python 3.11 ou une version compatible avec les dépendances.
- Jupyter Notebook ou JupyterLab.
- pip.
- Un environnement virtuel Python recommandé.

### 3.2 Cloner le projet

```bash
git clone <URL_DU_DEPOT_GITHUB>
cd FloodRisk_MLflow
```

Remplacer `<URL_DU_DEPOT_GITHUB>` par l'adresse réelle du dépôt GitHub.

### 3.3 Créer un environnement virtuel

Sous Windows :

```bash
python -m venv venv
```

Activer l'environnement :

```bash
venv\Scripts\activate
```

### 3.4 Installer les dépendances

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 3.5 Lancer Jupyter Notebook

```bash
jupyter notebook
```

Ouvrir ensuite les notebooks présents dans le dossier `notebooks/`.

---

## 4. Structure du projet

L'organisation du projet est la suivante :

```text
FloodRisk_MLflow/
│
├── data/
│   ├── raw/
│   │   └── flood_risk_dataset_india.csv
│   │
│   └── processed/
│       └── flood_clean.csv
│
├── notebooks/
│   ├── 01_EDA.ipynb
│   ├── 02_Preprocessing.ipynb
│   └── 03_Model_Development.ipynb
│
├── src/
│   ├── __init__.py
│   ├── preprocess.py
│   ├── train.py
│   ├── evaluate.py
│   └── predict.py
│
├── models/
│   ├── flood_risk_india_optimized.pkl
│   └── flood_risk_best_model.pkl
│
├── artifacts/
│   ├── figures/
│   ├── reports/
│   └── confusion_matrices/
│
├── mlruns/
│
├── mlflow.db
│
├── requirements.txt
│
└── README.md
```

**Description des dossiers :**

- `data/raw/` : contient le dataset original.
- `data/processed/` : contient les données nettoyées et préparées.
- `notebooks/` : contient les notebooks d'exploration, de prétraitement et de développement des modèles.
- `src/` : contient les scripts Python du projet.
- `models/` : contient les modèles entraînés et sauvegardés.
- `artifacts/figures/` : contient les visualisations générées.
- `artifacts/reports/` : contient les rapports et les résultats d'évaluation.
- `artifacts/confusion_matrices/` : contient les matrices de confusion.
- `mlruns/` et `mlflow.db` : permettent de stocker les informations de suivi MLflow.

---

## 5. Analyse exploratoire des données (EDA)

La première étape consiste à réaliser une analyse exploratoire des données afin de comprendre leur structure et d'identifier les éventuels problèmes de qualité.

Les opérations effectuées comprennent :

- Chargement du dataset avec Pandas.
- Analyse du nombre de lignes et de colonnes.
- Inspection des types de données.
- Identification des valeurs manquantes.
- Recherche des doublons.
- Analyse statistique des variables numériques.
- Étude de la distribution de la variable cible.
- Visualisation des distributions.
- Analyse des corrélations entre les variables.

Les principales bibliothèques utilisées sont :

- Pandas
- NumPy
- Matplotlib
- Seaborn

Les résultats de cette étape permettent de mieux comprendre les données avant leur préparation pour le Machine Learning.

---

## 6. Prétraitement des données

Le prétraitement permet de transformer les données brutes en données exploitables par les algorithmes de Machine Learning.

### 6.1 Nettoyage

Les opérations de nettoyage comprennent :

- Traitement des valeurs manquantes.
- Vérification des doublons.
- Contrôle des types de données.
- Vérification des valeurs incohérentes.

### 6.2 Encodage des variables catégorielles

Les variables catégorielles sont converties en variables numériques grâce à `OneHotEncoder`.

### 6.3 Normalisation

Les variables numériques sont standardisées à l'aide de `StandardScaler`.

### 6.4 Feature Engineering

De nouvelles variables sont créées afin de représenter certaines relations entre les facteurs météorologiques et hydrologiques.

Exemples :

- `Rainfall_Humidity`
- `Rainfall_Discharge`
- `Water_Discharge`
- `Rainfall_Historical`
- `Water_Elevation_Ratio`
- `Log_Rainfall`
- `Log_River_Discharge`
- `Log_Population`

### 6.5 Séparation des données

Les données sont divisées en deux ensembles :

- Training set : utilisé pour entraîner les modèles.
- Testing set : utilisé pour évaluer leurs performances sur des données non utilisées pendant l'entraînement.

Le prétraitement est intégré dans des pipelines Scikit-learn afin de garantir une application cohérente des transformations.

---

## 7. Entraînement des modèles

Plusieurs algorithmes de classification sont étudiés :

| Modèle | Description |
|---|---|
| Logistic Regression | Modèle de classification linéaire |
| Random Forest | Ensemble d'arbres de décision |
| Gradient Boosting | Modèle basé sur l'apprentissage séquentiel |
| Extra Trees | Ensemble d'arbres extrêmement randomisés |
| HistGradientBoosting | Variante optimisée du Gradient Boosting |

### 7.1 Optimisation des hyperparamètres

Une recherche d'hyperparamètres est effectuée avec `RandomizedSearchCV`.

Cette méthode permet de tester différentes combinaisons de paramètres afin d'identifier une configuration performante.

### 7.2 Validation croisée

La validation croisée permet d'évaluer la stabilité des performances des modèles sur plusieurs divisions des données d'entraînement.

### 7.3 Modèles sauvegardés

Les modèles entraînés sont sauvegardés au format Pickle ou Joblib dans le dossier `models/`.

---

## 8. Suivi des expériences avec MLflow

MLflow est utilisé pour assurer le suivi des expériences de Machine Learning.

### 8.1 Pourquoi MLflow ?

MLflow permet de :

- Suivre les différentes expériences.
- Enregistrer les hyperparamètres.
- Enregistrer les métriques.
- Sauvegarder les modèles.
- Conserver les artefacts.
- Comparer les performances des modèles.
- Faciliter la reproduction des expériences.

### 8.2 Tracking manuel

Le suivi manuel utilise notamment :

```python
mlflow.log_param()
mlflow.log_metric()
mlflow.log_artifact()
```

Ces fonctions permettent d'enregistrer explicitement les paramètres, les métriques et les fichiers générés.

### 8.3 Autologging

Le mécanisme `mlflow.sklearn.autolog()` permet d'automatiser l'enregistrement de plusieurs informations liées à l'entraînement des modèles Scikit-learn.

Exemple :

```python
import mlflow.sklearn

mlflow.sklearn.autolog()

with mlflow.start_run(run_name="Autolog_Best_Model"):
    model.fit(X_train, y_train)
```

Les métriques calculées après l'entraînement sur le jeu de test peuvent également être enregistrées explicitement avec `mlflow.log_metrics()`.

### 8.4 Lancer l'interface MLflow

Depuis le terminal, à la racine du projet :

```bash
python -m mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000
```

Ouvrir ensuite :

http://localhost:5000

L'interface permet de visualiser les expériences, les runs, les paramètres, les métriques et les modèles enregistrés.

---

## 9. Comparaison des modèles

Après l'entraînement, les modèles sont évalués et comparés à l'aide de plusieurs métriques.

### 9.1 Métriques d'évaluation

| Métrique | Description |
|---|---|
| Accuracy | Proportion de prédictions correctes |
| Precision | Proportion de prédictions positives correctes parmi les prédictions positives |
| Recall | Proportion d'inondations réelles correctement détectées |
| F1-score | Moyenne harmonique de la précision et du recall |
| ROC-AUC | Capacité du modèle à distinguer les deux classes |

Dans un contexte de prévention des inondations, le Recall de la classe positive est particulièrement important, car il mesure la capacité du modèle à détecter les inondations réelles.

### 9.2 Matrice de confusion

La matrice de confusion permet d'observer :

- Les vrais négatifs.
- Les faux positifs.
- Les faux négatifs.
- Les vrais positifs.

Elle permet notamment d'identifier les inondations réelles qui n'ont pas été détectées par le modèle.

### 9.3 Classement des modèles

Les modèles sont comparés à travers un tableau récapitulatif contenant les principales métriques.

Le classement permet de sélectionner le modèle retenu selon les critères d'évaluation définis pour le projet.

Les résultats sont sauvegardés dans :

```text
artifacts/reports/model_comparison.csv
```

---

## 10. Model Registry

Le Model Registry de MLflow permet de centraliser la gestion des modèles de Machine Learning.

Il permet notamment de :

- Enregistrer un modèle sous un nom précis.
- Gérer les différentes versions.
- Suivre l'évolution du modèle.
- Identifier la version retenue pour l'utilisation.
- Faciliter le chargement du modèle enregistré.

Le modèle final peut être enregistré dans le Registry sous le nom :

```text
FloodRiskClassifier
```

Le Model Registry permet ainsi de mieux organiser le cycle de vie du modèle, depuis son entraînement jusqu'à son utilisation.

---

## 11. Nouvelle prédiction

Une fois le modèle entraîné et sauvegardé, il est possible de l'utiliser pour effectuer de nouvelles prédictions.

### 11.1 Charger le modèle

```python
import joblib

model = joblib.load("models/flood_risk_best_model.pkl")
```

### 11.2 Effectuer une prédiction

Le modèle reçoit des données ayant la même structure que les variables utilisées pendant son entraînement.

Exemple avec un échantillon du jeu de test :

```python
new_data = X_test_fe.iloc[[0]].copy()

prediction = model.predict(new_data)[0]

probabilities = model.predict_proba(new_data)[0]

print("Prédiction :", prediction)
print("Probabilité sans inondation :", probabilities[0])
print("Probabilité d'inondation :", probabilities[1])
```

### 11.3 Interprétation

- Si la prédiction est `0` : le modèle prédit l'absence d'inondation.
- Si la prédiction est `1` : le modèle prédit la présence d'une inondation.

Les probabilités retournées représentent les scores estimés par le modèle pour chaque classe. Elles ne doivent pas être interprétées automatiquement comme des probabilités parfaitement calibrées.

---

## 12. Résultats et conclusion

Ce projet a permis de mettre en place un workflow complet de Machine Learning pour la prédiction du risque d'inondation.

Les principales étapes réalisées sont :

1. Exploration et analyse des données.
2. Nettoyage et prétraitement.
3. Feature Engineering.
4. Entraînement de plusieurs modèles.
5. Optimisation des hyperparamètres.
6. Évaluation et comparaison des performances.
7. Suivi des expériences avec MLflow.
8. Sélection et sauvegarde du meilleur modèle.
9. Démonstration de nouvelles prédictions.

### 12.1 Résultats

Les performances finales doivent être renseignées à partir des résultats réellement obtenus lors de l'évaluation du modèle sélectionné.

| Métrique | Résultat |
|---|---|
| Accuracy | À compléter |
| Precision | À compléter |
| Recall | À compléter |
| F1-score | À compléter |
| ROC-AUC | À compléter |

### 12.2 Conclusion

Ce projet illustre l'application du Machine Learning à une problématique environnementale importante.

L'intégration de MLflow apporte une dimension MLOps au projet en permettant le suivi, la comparaison et la gestion des expériences et des modèles.

Les résultats doivent toutefois être interprétés en tenant compte de la qualité et du pouvoir prédictif du"# Flood_project" 
