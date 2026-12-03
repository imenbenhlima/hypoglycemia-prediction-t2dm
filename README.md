# 🩺 Prédiction du risque d'hypoglycémie chez les patients diabétiques de type 2

Projet académique de Machine Learning appliqué à la santé.

À partir des caractéristiques cliniques et biologiques d'un patient atteint de diabète de type 2 (T2DM), le modèle estime la probabilité qu'il présente un épisode d'hypoglycémie (`Yes = 1` / `No = 0`). Le modèle est ensuite déployé dans une interface web interactive (Streamlit).

> ⚠️ **Avertissement** : ce projet est réalisé dans un cadre pédagogique. Il ne constitue pas un dispositif médical et ne doit pas être utilisé pour une décision clinique réelle.

---

## 📌 Sommaire

1. [Objectif](#-objectif)
2. [Données](#-données)
3. [Méthodologie](#-méthodologie)
4. [Résultats](#-résultats)
5. [Limites](#-limites)
6. [Structure du projet](#-structure-du-projet)
7. [Installation](#-installation)
8. [Utilisation](#-utilisation)
9. [Pistes d'amélioration](#-pistes-damélioration)

---

## 🎯 Objectif

L'hypoglycémie est une complication grave chez les patients diabétiques de type 2, selon leur profil clinique, leurs analyses biologiques et leurs traitements. Le but est de :

- construire un modèle de classification binaire capable de détecter les patients à risque ;
- gérer correctement un **jeu de données petit et déséquilibré** ;
- fournir un outil simple pour tester des profils patients et ajuster le seuil de décision.

## 📊 Données

Cohorte **Shanghai T2DM** (fichier `data/raw/Shanghai_T2DM_Summary.xlsx`) :

| Élément | Valeur |
|---|---|
| Nombre de patients | 109 |
| Nombre de variables | 33 |
| Valeurs manquantes | 0 (dans l'analyse initiale) |
| Hommes / Femmes | 59 / 50 |
| Âge moyen | 60,3 ans |
| BMI moyen | 24,09 kg/m² |
| **Cible** : `Hypoglycemia (yes/no)` | 99 « No » (90,8 %) / 10 « Yes » (9,2 %) |

**Types de variables**

- *Numériques* : âge, taille, poids, BMI, durée du diabète, glycémie à jeun et postprandiale, HbA1c, peptide C, insuline, albumine glyquée, bilan lipidique, créatinine, eGFR, acide urique, urée…
- *Catégorielles* : consommation d'alcool, complications aiguës / macrovasculaires / microvasculaires, comorbidités, traitements antidiabétiques et autres traitements.

Les fichiers individuels de patients se trouvent dans `data/raw/Shanghai_T2DM/` (109 fichiers `.xls` / `.xlsx`).

> Le dataset est fortement **déséquilibré** (9,2 % de cas positifs) : l'accuracy seule est trompeuse.

## 🔬 Méthodologie

1. **Exploration (EDA)** : distribution du sexe, de l'âge, du BMI, de la cible, relation âge / hypoglycémie (graphiques dans `figures/`).
2. **Préparation** : encodage de la cible (`no → 0`, `yes → 1`), suppression de l'identifiant patient, nettoyage des noms de colonnes, typage numérique / catégoriel.
3. **Découpage stratifié Train / Test** (87 / 22 patients) qui conserve la proportion de cas positifs. Les fichiers résultants sont dans `data/processed/`.
4. **Pipeline scikit-learn** (évite toute fuite de données) :
   - numériques : imputation par la médiane + `StandardScaler` ;
   - catégorielles : imputation par la valeur la plus fréquente + `OneHotEncoder` ;
   - sélection des variables : `SelectKBest(f_classif, k=12)` ;
   - classifieur.
5. **Modèles comparés** (avec `class_weight="balanced"` quand disponible) :
   `LogisticRegression`, `RandomForest`, `SVC (RBF)`, `GradientBoosting`.
6. **Validation croisée stratifiée** (4 plis) sur le jeu d'entraînement.
7. **Calibrage du seuil de décision** sur les probabilités *out-of-fold* (score = F1 + 0,25 × Recall, seuils testés de 0,15 à 0,70) : une alerte est déclenchée si `p ≥ seuil`.
8. **Évaluation** sur le jeu de test indépendant (métrique principale : **ROC-AUC**), puis sauvegarde du meilleur modèle.
9. **Déploiement** : module d'inférence (`src/predict.py`) et application Streamlit (`src/app.py`).

## 📈 Résultats

| Élément | Valeur |
|---|---|
| Meilleur modèle | **RandomForestClassifier** (dans un `Pipeline` complet) |
| ROC-AUC (test) | **0,900** |
| Seuil de décision retenu | **0,51** |

Autres modèles (ROC-AUC test) : GradientBoosting ≈ 0,875, SVC ≈ 0,850. Avec le seuil abaissé à 0,16, le SVC donne Recall = 0,50, Précision = 0,33, F1 = 0,40.

Graphiques d'évaluation générés dans `figures/` : `roc_curves_test.png`, `confusion_matrix_best.png`, `top_features.png`.

## ⚠️ Limites

À garder en tête pour interpréter les résultats :

- **Très petit échantillon** : 109 patients, dont seulement 10 cas positifs. Le jeu de test contient **22 patients dont 2 cas positifs** : une seule prédiction différente change fortement Recall / Précision / F1.
- Le ROC-AUC est donc **très instable** et doit être lu avec prudence ; une validation croisée répétée ou un jeu de données plus grand serait nécessaire pour conclure.
- **Accuracy trompeuse** : prédire « No » pour tout le monde donne ~90 % d'accuracy mais 0 % de Recall sur la classe « Yes ». C'est pourquoi on se base sur le ROC-AUC et l'analyse Recall / Précision / seuil.
- Le seuil de 0,51 est un compromis ; en contexte médical, on privilégierait un seuil plus bas pour favoriser la détection (Recall), au prix de plus de fausses alertes.
- Données issues d'une seule cohorte : la généralisation à d'autres populations n'est pas démontrée.

## 🗂 Structure du projet

```
projet_glucose/
├── data/
│   ├── raw/
│   │   ├── Shanghai_T2DM_Summary.xlsx     # tableau récapitulatif (109 patients)
│   │   └── Shanghai_T2DM/                 # fichiers individuels des patients
│   └── processed/                         # X_train / X_test / y_train / y_test (CSV)
├── figures/                               # graphiques EDA et d'évaluation
├── models/
│   └── best_hypoglycemia_model.joblib     # pipeline + seuil + métadonnées
├── notebooks/
└── src/
    ├── load_data.py          # chargement du dataset
    ├── explore_data.py       # premier aperçu
    ├── check_values.py       # vérification des valeurs
    ├── eda.py                # analyse exploratoire
    ├── target_analysis.py    # analyse de la variable cible
    ├── visualization.py      # génération des graphiques EDA
    ├── prepare_data.py       # préparation des données
    ├── train_models.py       # pipeline, entraînement, CV, seuil
    ├── evaluate_model.py     # évaluation, courbes ROC, matrice de confusion, sauvegarde du modèle
    ├── predict.py            # inférence sur de nouveaux patients
    └── app.py                # interface Streamlit
```

## ⚙️ Installation

Prérequis : Python 3.10+.

```bash
# 1. Cloner / extraire le projet puis se placer à la racine
cd projet_glucose

# 2. (Recommandé) environnement virtuel
python -m venv venv
source venv/bin/activate        # Windows : venv\Scripts\activate

# 3. Dépendances
pip install pandas numpy scikit-learn joblib matplotlib seaborn openpyxl xlrd streamlit
```

> `openpyxl` lit les `.xlsx` et `xlrd` les anciens `.xls`.
> Le modèle fourni a été sauvegardé avec scikit-learn 1.7.x : pour éviter les avertissements de version, utilisez la même version ou ré-entraînez le modèle (voir ci-dessous).

## ▶️ Utilisation

Toutes les commandes se lancent **depuis la racine du projet**.

**1. Explorer les données**

```bash
python src/eda.py
python src/visualization.py
```

**2. Entraîner et comparer les modèles**

```bash
python src/train_models.py
```

**3. Évaluer et sauvegarder le meilleur modèle** (génère aussi les figures)

```bash
python src/evaluate_model.py
```

**4. Lancer l'application web**

```bash
streamlit run src/app.py
```

L'application est disponible sur http://localhost:8501. Elle permet de saisir ou charger un profil patient, d'ajuster le seuil de sensibilité et d'obtenir une estimation probabiliste du risque d'hypoglycémie.

**5. Prédire par script**

```python
import pandas as pd
from src.predict import predict_hypoglycemia_risk

patients = pd.read_csv("data/processed/X_test.csv")
print(predict_hypoglycemia_risk(patients))
```

La sortie contient la probabilité, la classe prédite (0/1) et le niveau de risque pour chaque patient.

## 🚀 Pistes d'amélioration

- Validation croisée répétée / *nested CV* pour une estimation plus fiable des performances.
- Techniques de rééquilibrage (SMOTE, sous-échantillonnage) à appliquer **dans** la validation croisée.
- Optimisation des hyperparamètres (`GridSearchCV` / `RandomizedSearchCV`).
- Explicabilité (importance par permutation, SHAP) pour interpréter les prédictions.
- Collecte de données supplémentaires ou validation externe sur une autre cohorte.

## 📚 Source des données

Cohorte *Shanghai T2DM* (109 patients diabétiques de type 2), fournie dans `data/raw/`. Merci de citer la source originale du dataset si vous publiez ou présentez ce travail.
