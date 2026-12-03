from pathlib import Path
import joblib
import pandas as pd

from train_models import EXPECTED_NUMERIC_COLS


def load_model_bundle(model_path: str = "models/best_hypoglycemia_model.joblib"):
    path = Path(model_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Modèle introuvable : '{model_path}'. Lance d'abord 'python src/evaluate_model.py'."
        )
    return joblib.load(path)


def prepare_features_for_inference(df: pd.DataFrame) -> pd.DataFrame:
    df_clean = df.copy()
    df_clean.columns = [c.strip() for c in df_clean.columns]

    expected_num_clean = [c.strip() for c in EXPECTED_NUMERIC_COLS]
    num_cols = [c for c in expected_num_clean if c in df_clean.columns]
    cat_cols = [c for c in df_clean.columns if c not in num_cols]

    for col in num_cols:
        df_clean[col] = pd.to_numeric(df_clean[col], errors="coerce")

    for col in cat_cols:
        df_clean[col] = df_clean[col].fillna("Missing").astype(str).str.strip()

    return df_clean


def predict_hypoglycemia_risk(
    patients_df: pd.DataFrame,
    model_path: str = "models/best_hypoglycemia_model.joblib",
) -> pd.DataFrame:
    bundle = load_model_bundle(model_path)
    pipeline = bundle["pipeline"]
    threshold = float(bundle["threshold"])
    model_name = bundle["model_name"]

    X_inf = prepare_features_for_inference(patients_df)
    proba_pos = pipeline.predict_proba(X_inf)[:, 1]
    preds = (proba_pos >= threshold).astype(int)

    results = pd.DataFrame(
        {
            "Patient_Index": patients_df.index,
            "Modèle": model_name,
            "Seuil": round(threshold, 2),
            "Probabilité_Hypoglycémie": [round(float(p), 4) for p in proba_pos],
            "Prédiction_Classe": preds,
            "Niveau_Risque": [
                "Risque d'hypoglycémie (Yes)" if pred == 1 else "Pas d'alerte (No)"
                for pred in preds
            ],
        }
    )
    return results


def main():
    test_path = Path("data/processed/X_test.csv")
    y_test_path = Path("data/processed/y_test.csv")

    if not test_path.exists():
        raise FileNotFoundError(
            "Fichier 'data/processed/X_test.csv' introuvable. Lance d'abord 'python src/prepare_data.py'."
        )

    X_test = pd.read_csv(test_path)
    # Exemple sur les 6 premiers patients du jeu de test
    sample_patients = X_test.head(6)
    res_df = predict_hypoglycemia_risk(sample_patients)

    if y_test_path.exists():
        y_test = pd.read_csv(y_test_path).squeeze("columns").astype(int)
        res_df["Réalité_Test"] = y_test.head(6).values

    print("\n=== Simulation de prédiction sur un échantillon de patients (Test Set) ===")
    print(res_df.to_string(index=False))


if __name__ == "__main__":
    main()