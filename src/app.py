from pathlib import Path
import sys
import joblib
import numpy as np
import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.predict import prepare_features_for_inference
from src.train_models import EXPECTED_NUMERIC_COLS

st.set_page_config(
    page_title="Prédiction du risque d'hypoglycémie (T2DM)",
    page_icon="🩺",
    layout="wide",
)

MODEL_PATH = PROJECT_ROOT / "models" / "best_hypoglycemia_model.joblib"
TRAIN_DATA_PATH = PROJECT_ROOT / "data" / "processed" / "X_train.csv"


@st.cache_resource
def load_bundle(path: Path):
    if not path.exists():
        raise FileNotFoundError(f"Modèle introuvable : '{path}'.")
    return joblib.load(path)


@st.cache_data
def load_reference_data(path: Path):
    if not path.exists():
        return None
    df = pd.read_csv(path)
    df.columns = [c.strip() for c in df.columns]
    return df


def build_default_row(ref_df: pd.DataFrame | None) -> dict:
    num_clean = [c.strip() for c in EXPECTED_NUMERIC_COLS]
    row = {}
    if ref_df is not None:
        for col in ref_df.columns:
            if col in num_clean:
                s = pd.to_numeric(ref_df[col], errors="coerce")
                val = s.median()
                row[col] = float(val) if pd.notna(val) else 0.0
            else:
                s = ref_df[col].fillna("Missing").astype(str).str.strip()
                mode_vals = s.mode()
                row[col] = mode_vals.iloc[0] if len(mode_vals) > 0 else "Missing"
    return row


def main():
    st.title("🩺 Prédiction du risque d'hypoglycémie — Diabète de Type 2")
    st.caption(
        "Prototype interactif PFE • Modèle entraîné sur la cohorte Shanghai T2DM (109 patients)"
    )

    if not MODEL_PATH.exists():
        st.error(
            "Le modèle 'models/best_hypoglycemia_model.joblib' est introuvable. "
            "Lance d'abord `python src/evaluate_model.py`."
        )
        return

    bundle = load_bundle(MODEL_PATH)
    pipeline = bundle["pipeline"]
    default_threshold = float(bundle.get("threshold", 0.5))
    model_name = bundle.get("model_name", "Modèle ML")
    test_auc = bundle.get("test_roc_auc", None)

    ref_df = load_reference_data(TRAIN_DATA_PATH)
    defaults = build_default_row(ref_df)

    with st.sidebar:
        st.header("Paramètres du modèle")
        st.write(f"**Modèle actif :** `{model_name}`")
        if test_auc is not None and not np.isnan(test_auc):
            st.write(f"**ROC-AUC (Test) :** `{test_auc:.3f}`")
        st.write(f"**Seuil calibré (CV) :** `{default_threshold:.2f}`")

        threshold = st.slider(
            "Seuil de décision (probabilité)",
            min_value=0.05,
            max_value=0.90,
            value=round(default_threshold, 2),
            step=0.01,
        )

        st.divider()
        if ref_df is not None and len(ref_df) > 0:
            if st.button("Charger un patient aléatoire"):
                st.session_state["random_idx"] = int(np.random.randint(0, len(ref_df)))

    sample_row = defaults.copy()
    if ref_df is not None and "random_idx" in st.session_state:
        idx = st.session_state["random_idx"]
        if 0 <= idx < len(ref_df):
            sample_row = ref_df.iloc[idx].to_dict()
            st.info(f"Profil chargé depuis le jeu d'entraînement (ligne #{idx}).")

    st.subheader("Caractéristiques du patient")

    num_clean = [c.strip() for c in EXPECTED_NUMERIC_COLS]
    all_cols = list(sample_row.keys())
    num_cols = [c for c in all_cols if c in num_clean]
    cat_cols = [c for c in all_cols if c not in num_clean]

    user_input = {}
    tab_num, tab_cat = st.tabs(
        [f"Numériques ({len(num_cols)})", f"Catégorielles ({len(cat_cols)})"]
    )

    with tab_num:
        cols_grid = st.columns(3)
        for i, col in enumerate(num_cols):
            with cols_grid[i % 3]:
                raw_val = sample_row.get(col, 0.0)
                num_val = pd.to_numeric(raw_val, errors="coerce")
                init_float = float(num_val) if pd.notna(num_val) else 0.0
                user_input[col] = st.number_input(
                    label=col,
                    value=init_float,
                    step=0.1,
                    format="%.4f" if abs(init_float) < 1 else "%.2f",
                    key=f"num_{col}",
                )

    with tab_cat:
        cols_cat_grid = st.columns(2)
        for i, col in enumerate(cat_cols):
            with cols_cat_grid[i % 2]:
                init_str = str(sample_row.get(col, "Missing")).strip()
                options = [init_str]
                if ref_df is not None and col in ref_df.columns:
                    unique_opts = (
                        ref_df[col]
                        .fillna("Missing")
                        .astype(str)
                        .str.strip()
                        .unique()
                        .tolist()
                    )
                    for opt in unique_opts:
                        if opt not in options:
                            options.append(opt)
                if "Missing" not in options:
                    options.append("Missing")

                user_input[col] = st.selectbox(
                    label=col,
                    options=options,
                    index=0,
                    key=f"cat_{col}",
                )

    st.divider()

    if st.button("🔍 Prédire le risque d'hypoglycémie", type="primary"):
        input_df = pd.DataFrame([user_input])
        X_inf = prepare_features_for_inference(input_df)
        proba = float(pipeline.predict_proba(X_inf)[0, 1])
        pred_class = int(proba >= threshold)

        c1, c2, c3 = st.columns(3)
        c1.metric("Probabilité estimée", f"{proba * 100:.2f} %")
        c2.metric("Seuil appliqué", f"{threshold * 100:.0f} %")
        c3.metric("Classe prédite", f"{pred_class} ({'Yes' if pred_class == 1 else 'No'})")

        if pred_class == 1:
            st.warning(
                "⚠️ **Alerte : Risque d'hypoglycémie détecté** (probabilité >= seuil)."
            )
        else:
            st.success("✅ **Pas d'alerte d'hypoglycémie au seuil actuel**.")


if __name__ == "__main__":
    main()