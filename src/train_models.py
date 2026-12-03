from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC

EXPECTED_NUMERIC_COLS = [
    "Gender (Female=1, Male=2)",
    "Age (years)",
    "Height (m)",
    "Weight (kg)",
    "BMI (kg/m2)",
    "Smoking History (pack year)",
    "Duration of diabetes (years)",
    "Fasting Plasma Glucose (mg/dl)",
    "2-hour Postprandial Plasma Glucose (mg/dl)",
    "Fasting C-peptide (nmol/L)",
    "2-hour Postprandial C-peptide (nmol/L)",
    "Fasting Insulin (pmol/L)",
    "2-hour Postprandial insulin (pmol/L)",
    "HbA1c (mmol/mol)",
    "Glycated Albumin (%)",
    "Total Cholesterol (mmol/L)",
    "Triglyceride (mmol/L)",
    "High-Density Lipoprotein Cholesterol (mmol/L)",
    "Low-Density Lipoprotein Cholesterol (mmol/L)",
    "Creatinine (umol/L)",
    "Estimated Glomerular Filtration Rate  (ml/min/1.73m2)",
    "Uric Acid (mmol/L)",
    "Blood Urea Nitrogen (mmol/L)",
]


def load_processed_data(processed_dir: str = "data/processed"):
    p = Path(processed_dir)
    X_train = pd.read_csv(p / "X_train.csv")
    X_test = pd.read_csv(p / "X_test.csv")
    y_train = pd.read_csv(p / "y_train.csv").squeeze("columns").astype(int)
    y_test = pd.read_csv(p / "y_test.csv").squeeze("columns").astype(int)

    X_train.columns = [c.strip() for c in X_train.columns]
    X_test.columns = [c.strip() for c in X_test.columns]
    expected_num_clean = [c.strip() for c in EXPECTED_NUMERIC_COLS]

    num_cols = [c for c in expected_num_clean if c in X_train.columns]
    cat_cols = [c for c in X_train.columns if c not in num_cols]

    for col in num_cols:
        X_train[col] = pd.to_numeric(X_train[col], errors="coerce")
        X_test[col] = pd.to_numeric(X_test[col], errors="coerce")

    for col in cat_cols:
        X_train[col] = X_train[col].fillna("Missing").astype(str).str.strip()
        X_test[col] = X_test[col].fillna("Missing").astype(str).str.strip()

    return X_train, X_test, y_train, y_test, num_cols, cat_cols


def build_preprocessor(num_cols: list[str], cat_cols: list[str]) -> ColumnTransformer:
    num_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    cat_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", num_pipe, num_cols),
            ("cat", cat_pipe, cat_cols),
        ]
    )


def find_best_threshold(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    best_thresh = 0.5
    best_score = -1.0
    for t in np.linspace(0.15, 0.70, 56):
        preds = (y_prob >= t).astype(int)
        rec = recall_score(y_true, preds, zero_division=0)
        f1 = f1_score(y_true, preds, zero_division=0)
        # Priorité au F1 avec un petit bonus au Recall pour la détection d'hypoglycémie
        score = f1 + 0.25 * rec
        if score > best_score:
            best_score = score
            best_thresh = float(t)
    return best_thresh


def main():
    X_train, X_test, y_train, y_test, num_cols, cat_cols = load_processed_data()
    preprocessor = build_preprocessor(num_cols, cat_cols)

    # k="all" ou k=12 : on garde les 12 features les plus informatives après prétraitement
    models = {
        "LogisticRegression": LogisticRegression(
            max_iter=1000, C=0.5, class_weight="balanced", random_state=42
        ),
        "RandomForest": RandomForestClassifier(
            n_estimators=300,
            max_depth=4,
            min_samples_leaf=2,
            class_weight="balanced",
            random_state=42,
        ),
        "SVC": SVC(
            kernel="rbf",
            C=1.0,
            probability=True,
            class_weight="balanced",
            random_state=42,
        ),
        "GradientBoosting": GradientBoostingClassifier(
            n_estimators=100, learning_rate=0.05, max_depth=2, random_state=42
        ),
    }

    cv = StratifiedKFold(n_splits=4, shuffle=True, random_state=42)
    best_overall_auc = -1.0
    best_bundle = None

    for name, clf in models.items():
        pipe = Pipeline(
            steps=[
                ("prep", preprocessor),
                ("select", SelectKBest(score_func=f_classif, k=12)),
                ("model", clf),
            ]
        )

        cv_res = cross_validate(
            pipe,
            X_train,
            y_train,
            cv=cv,
            scoring=["recall", "f1", "roc_auc"],
            return_train_score=False,
        )

        oof_proba = cross_val_predict(
            pipe, X_train, y_train, cv=cv, method="predict_proba"
        )[:, 1]
        best_thresh = find_best_threshold(y_train.values, oof_proba)

        pipe.fit(X_train, y_train)
        y_proba = pipe.predict_proba(X_test)[:, 1]
        y_pred_thresh = (y_proba >= best_thresh).astype(int)

        rec = recall_score(y_test, y_pred_thresh, zero_division=0)
        prec = precision_score(y_test, y_pred_thresh, zero_division=0)
        f1 = f1_score(y_test, y_pred_thresh, zero_division=0)
        auc = roc_auc_score(y_test, y_proba) if len(np.unique(y_test)) > 1 else np.nan

        print("\n" + "=" * 55)
        print(f"Modèle : {name} | Seuil optimisé (CV) : {best_thresh:.2f}")
        print(
            f"CV (4-fold train) -> Recall: {cv_res['test_recall'].mean():.3f} | "
            f"F1: {cv_res['test_f1'].mean():.3f} | ROC-AUC: {cv_res['test_roc_auc'].mean():.3f}"
        )
        print(
            f"Test (seuil {best_thresh:.2f}) -> Recall: {rec:.3f} | Precision: {prec:.3f} | "
            f"F1: {f1:.3f} | ROC-AUC: {auc:.3f}"
        )
        print("Confusion Matrix (Test) [TN FP / FN TP]:")
        print(confusion_matrix(y_test, y_pred_thresh))
        print(classification_report(y_test, y_pred_thresh, digits=3, zero_division=0))

        if not np.isnan(auc) and auc > best_overall_auc:
            best_overall_auc = auc
            best_bundle = {
                "model_name": name,
                "pipeline": pipe,
                "threshold": best_thresh,
                "test_roc_auc": auc,
            }

    if best_bundle is not None:
        models_dir = Path("models")
        models_dir.mkdir(parents=True, exist_ok=True)
        save_path = models_dir / "best_hypoglycemia_model.joblib"
        joblib.dump(best_bundle, save_path)
        print("\n" + "=" * 55)
        print(
            f"Meilleur modèle sauvegardé : {best_bundle['model_name']} "
            f"(ROC-AUC test = {best_bundle['test_roc_auc']:.3f}, seuil = {best_bundle['threshold']:.2f}) "
            f"dans '{save_path}' ✅"
        )


if __name__ == "__main__":
    main()