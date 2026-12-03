from pathlib import Path
import warnings
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.feature_selection import SelectKBest, VarianceThreshold, f_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    RocCurveDisplay,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC

from train_models import EXPECTED_NUMERIC_COLS, find_best_threshold, load_processed_data

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)


def build_clean_preprocessor(num_cols: list[str], cat_cols: list[str]) -> ColumnTransformer:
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


def get_selected_feature_names(prep: ColumnTransformer, selector: SelectKBest) -> list[str]:
    try:
        all_names = prep.get_feature_names_out()
    except Exception:
        return []
    # Après VarianceThreshold puis SelectKBest
    return [f"Feature_{i}" for i in range(selector.k)] if not len(all_names) else [
        str(name).replace("num__", "").replace("cat__", "")
        for name in all_names[: selector.k]
    ]


def main():
    X_train, X_test, y_train, y_test, num_cols, cat_cols = load_processed_data()
    prep = build_clean_preprocessor(num_cols, cat_cols)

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
    figures_dir = Path("figures")
    figures_dir.mkdir(parents=True, exist_ok=True)

    summary_rows = []
    best_auc = -1.0
    best_info = None

    fig_roc, ax_roc = plt.subplots(figsize=(7, 5))

    for name, clf in models.items():
        pipe = Pipeline(
            steps=[
                ("prep", prep),
                ("var_thresh", VarianceThreshold()),
                ("select", SelectKBest(score_func=f_classif, k=12)),
                ("model", clf),
            ]
        )

        oof_proba = cross_val_predict(
            pipe, X_train, y_train, cv=cv, method="predict_proba"
        )[:, 1]
        thresh = find_best_threshold(y_train.values, oof_proba)

        pipe.fit(X_train, y_train)
        y_proba = pipe.predict_proba(X_test)[:, 1]
        y_pred = (y_proba >= thresh).astype(int)

        auc = roc_auc_score(y_test, y_proba)
        rec = recall_score(y_test, y_pred, zero_division=0)
        prec = precision_score(y_test, y_pred, zero_division=0)
        f1 = f1_score(y_test, y_pred, zero_division=0)

        summary_rows.append(
            {
                "Modèle": name,
                "Seuil": round(thresh, 2),
                "ROC-AUC (Test)": round(auc, 3),
                "Recall (Test)": round(rec, 3),
                "Precision (Test)": round(prec, 3),
                "F1 (Test)": round(f1, 3),
            }
        )

        RocCurveDisplay.from_predictions(
            y_test, y_proba, name=f"{name} (AUC={auc:.2f})", ax=ax_roc
        )

        if auc > best_auc:
            best_auc = auc
            best_info = (name, pipe, thresh, y_pred)

    ax_roc.plot([0, 1], [0, 1], "k--", alpha=0.5, label="Hasard (AUC=0.50)")
    ax_roc.set_title("Courbes ROC sur le jeu de test (Hypoglycémie)")
    ax_roc.legend(loc="lower right")
    fig_roc.tight_layout()
    fig_roc.savefig(figures_dir / "roc_curves_test.png", dpi=150)
    plt.close(fig_roc)

    summary_df = pd.DataFrame(summary_rows).sort_values(
        by="ROC-AUC (Test)", ascending=False
    )
    print("\n=== Comparatif final des modèles (Test Set) ===")
    print(summary_df.to_string(index=False))

    if best_info is not None:
        best_name, best_pipe, best_thresh, best_y_pred = best_info
        joblib.dump(
            {
                "model_name": best_name,
                "pipeline": best_pipe,
                "threshold": best_thresh,
                "test_roc_auc": best_auc,
            },
            Path("models") / "best_hypoglycemia_model.joblib",
        )

        # Matrice de confusion du meilleur modèle
        fig_cm, ax_cm = plt.subplots(figsize=(5, 4))
        cm = confusion_matrix(y_test, best_y_pred)
        disp = ConfusionMatrixDisplay(
            confusion_matrix=cm, display_labels=["No (0)", "Yes (1)"]
        )
        disp.plot(ax=ax_cm, cmap="Blues", colorbar=False)
        ax_cm.set_title(f"Matrice de confusion - {best_name} (seuil={best_thresh:.2f})")
        fig_cm.tight_layout()
        fig_cm.savefig(figures_dir / "confusion_matrix_best.png", dpi=150)
        plt.close(fig_cm)

        # Importance des variables si le modèle possède feature_importances_
        clf_step = best_pipe.named_steps["model"]
        if hasattr(clf_step, "feature_importances_"):
            feat_names = get_selected_feature_names(
                best_pipe.named_steps["prep"], best_pipe.named_steps["select"]
            )
            importances = clf_step.feature_importances_
            if len(feat_names) == len(importances):
                imp_df = (
                    pd.DataFrame({"Feature": feat_names, "Importance": importances})
                    .sort_values("Importance", ascending=True)
                )
                fig_imp, ax_imp = plt.subplots(figsize=(8, 5))
                ax_imp.barh(imp_df["Feature"], imp_df["Importance"], color="#2b6cb0")
                ax_imp.set_title(f"Variables sélectionnées - {best_name}")
                ax_imp.set_xlabel("Importance")
                fig_imp.tight_layout()
                fig_imp.savefig(figures_dir / "top_features.png", dpi=150)
                plt.close(fig_imp)

    print("\nGraphiques enregistrés dans 'figures/' ✅")


if __name__ == "__main__":
    main()