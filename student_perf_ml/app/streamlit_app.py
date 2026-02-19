# app/streamlit_app.py
from __future__ import annotations

import numpy as np
import pandas as pd
import joblib
from pathlib import Path

import streamlit as st
import shap


# -----------------------------------------------------------------------------
# Project paths (robust for "drop-in and run")
# -----------------------------------------------------------------------------
def find_project_root() -> Path:
    """
    Assumes this file lives at: <project_root>/app/streamlit_app.py
    If you place it elsewhere, it will still try to locate the project root.
    """
    here = Path(__file__).resolve()
    # common: project_root/app/streamlit_app.py
    if here.parent.name == "app":
        return here.parent.parent
    # fallback: search upwards for data/ or models/
    for p in [here.parent, *here.parents]:
        if (p / "data").exists() and (p / "models").exists():
            return p
    return here.parent


ROOT = find_project_root()
MODELS_DIR = ROOT / "models"
DATA_PATH = ROOT / "data" / "processed" / "students_cleaned.csv"

MLR_PATH = MODELS_DIR / "mlr_model.joblib"
RF_PATH = MODELS_DIR / "rf_model.joblib"


# -----------------------------------------------------------------------------
# Load artifacts (cached)
# -----------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def load_dataset(path: Path) -> pd.DataFrame:
    if not path.exists():
        fallback = Path("/mnt/data/students_cleaned.csv")
        if fallback.exists():
            path = fallback
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found at: {path}")
    return pd.read_csv(path)


@st.cache_resource(show_spinner=False)
def load_model(path: Path):
    if path.exists():
        return joblib.load(path)
    return None


df = load_dataset(DATA_PATH)
mlr_pipe = load_model(MLR_PATH)
rf_pipe = load_model(RF_PATH)

if mlr_pipe is None and rf_pipe is None:
    st.error(
        "No models found. Please run notebooks 03_train_mlr.ipynb and 04_train_rf_compare.ipynb "
        "to generate models/mlr_model.joblib and models/rf_model.joblib."
    )
    st.stop()

TARGET = "Grade6" if "Grade6" in df.columns else "Grade"
if TARGET not in df.columns:
    st.error(f"Target column not found. Expected '{TARGET}' or 'Grade'.")
    st.stop()

FEATURE_COLS = [c for c in df.columns if c != TARGET]


# -----------------------------------------------------------------------------
# Utility: feature engineering (Motivation_Score and Focus_Score)
# -----------------------------------------------------------------------------
def _minmax(value: float, col: str) -> float:
    cmin = float(df[col].min())
    cmax = float(df[col].max())
    return float((value - cmin) / (cmax - cmin + 1e-9))


def compute_motivation_focus(
    study_hours: float,
    participation: float,
    extracurricular_yes: bool,
    stress_level: float,
    sleep_hours: float,
) -> tuple[float, float]:
    """
    Motivation = 0.45*study_n + 0.45*part_n + 0.10*extra_bin
    Focus      = 0.55*sleep_n + 0.45*(1 - stress_n)
    where *_n are min-max normalized using dataset statistics.
    """
    extra_bin = 1.0 if extracurricular_yes else 0.0
    study_n = _minmax(study_hours, "Study_Hours_per_Week")
    part_n = _minmax(participation, "Participation_Score")
    stress_n = _minmax(stress_level, "Stress_Level (1-10)")
    sleep_n = _minmax(sleep_hours, "Sleep_Hours_per_Night")

    motivation = np.clip(0.45 * study_n + 0.45 * part_n + 0.10 * extra_bin, 0, 1)
    focus = np.clip(0.55 * sleep_n + 0.45 * (1 - stress_n), 0, 1)
    return float(motivation), float(focus)


# -----------------------------------------------------------------------------
# SHAP explainers (initialized lazily + cached per session)
# -----------------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def _get_transformed_with_names(pipe, X_df: pd.DataFrame):
    pre = pipe.named_steps["preprocess"]
    X_t = pre.transform(X_df)
    try:
        names = pre.get_feature_names_out()
        names = [str(n) for n in names]
    except Exception:
        names = [f"f{i}" for i in range(X_t.shape[1])]
    return X_t, names


@st.cache_resource(show_spinner=False)
def get_mlr_explainer(_mlr_pipe, _df: pd.DataFrame, _feature_cols: list[str]):
    if _mlr_pipe is None:
        return None
    bg = _df[_feature_cols].sample(n=min(300, len(_df)), random_state=42)
    bg_t, _ = _get_transformed_with_names(_mlr_pipe, bg)
    clf = _mlr_pipe.named_steps["clf"]
    return shap.LinearExplainer(clf, bg_t)


@st.cache_resource(show_spinner=False)
def get_rf_explainer(_rf_pipe, _df: pd.DataFrame, _feature_cols: list[str]):
    if _rf_pipe is None:
        return None
    bg = _df[_feature_cols].sample(n=min(300, len(_df)), random_state=42)
    bg_t, feat_names = _get_transformed_with_names(_rf_pipe, bg)
    clf = _rf_pipe.named_steps["clf"]
    return shap.TreeExplainer(clf, data=bg_t, feature_names=feat_names)


# -----------------------------------------------------------------------------
# Dynamic dropdown options from dataset
# -----------------------------------------------------------------------------
def uniq(col, fallback):
    if col in df.columns:
        vals = df[col].dropna().unique().tolist()
        vals = sorted([str(v) for v in vals])
        return vals if vals else fallback
    return fallback


GENDER_OPTS = uniq("Gender", ["Male", "Female", "Other"])
DEPT_OPTS = uniq("Department", ["CSE", "ECE", "EEE", "IT", "MECH", "CIVIL", "Other"])
PARENT_EDU_OPTS = uniq("Parent_Education_Level", ["Low", "Medium", "High"])
INCOME_OPTS = uniq("Family_Income_Level", ["Low", "Middle", "High"])
YESNO = ["Yes", "No"]


# -----------------------------------------------------------------------------
# Prediction core
# -----------------------------------------------------------------------------
def run_prediction(
    model_choice: str,
    gender: str,
    age: int,
    department: str,
    attendance: float,
    study_hours: float,
    participation: float,
    assignments: float,
    quizzes: float,
    midterm: float,
    final: float,
    projects: float,
    extracurricular: str,
    internet_access: str,
    parent_edu: str,
    income_level: str,
    stress_level: float,
    sleep_hours: float,
):
    extra_yes = (extracurricular == "Yes")
    motivation, focus = compute_motivation_focus(
        study_hours=study_hours,
        participation=participation,
        extracurricular_yes=extra_yes,
        stress_level=stress_level,
        sleep_hours=sleep_hours,
    )

    row = {
        "Gender": gender,
        "Age": age,
        "Department": department,
        "Attendance (%)": attendance,
        "Study_Hours_per_Week": study_hours,
        "Participation_Score": participation,
        "Assignments_Avg": assignments,
        "Quizzes_Avg": quizzes,
        "Midterm_Score": midterm,
        "Final_Score": final,
        "Projects_Score": projects,
        "Extracurricular_Activities": extracurricular,
        "Internet_Access_at_Home": internet_access,
        "Parent_Education_Level": parent_edu,
        "Family_Income_Level": income_level,
        "Stress_Level (1-10)": stress_level,
        "Sleep_Hours_per_Night": sleep_hours,
        "Motivation_Score": motivation,
        "Focus_Score": focus,
    }

    x = pd.DataFrame([row])

    # Fill missing expected columns (defensive)
    for c in FEATURE_COLS:
        if c not in x.columns:
            x[c] = np.nan
    x = x[FEATURE_COLS]

    pipe = mlr_pipe if model_choice == "MLR" else rf_pipe
    if pipe is None:
        raise FileNotFoundError(f"{model_choice} model not found. Train and save it in models/ first.")

    pred = pipe.predict(x)[0]
    proba = pipe.predict_proba(x)[0]
    classes = list(pipe.named_steps["clf"].classes_)

    proba_df = (
        pd.DataFrame({"Grade": classes, "Probability": proba})
        .sort_values("Probability", ascending=False)
        .reset_index(drop=True)
    )
    confidence = float(proba_df.iloc[0]["Probability"]) * 100.0

    # SHAP top features
    try:
        x_t, feat_names = _get_transformed_with_names(pipe, x)

        if model_choice == "MLR":
            explainer = get_mlr_explainer(mlr_pipe, df, FEATURE_COLS)
        else:
            explainer = get_rf_explainer(rf_pipe, df, FEATURE_COLS)

        shap_vals = explainer.shap_values(x_t)
        class_idx = classes.index(pred)

        if isinstance(shap_vals, list):
            sv = np.array(shap_vals[class_idx][0]).reshape(-1)
        else:
            arr = np.array(shap_vals)
            if arr.ndim == 3:
                if arr.shape[0] == 1:
                    sv = arr[0, :, class_idx]
                elif arr.shape[0] == len(classes):
                    sv = arr[class_idx, 0, :]
                else:
                    sv = arr[0, :]
            else:
                sv = arr.reshape(-1)

        impact_df = (
            pd.DataFrame({"Feature": feat_names, "SHAP_Value": sv, "Abs_Impact": np.abs(sv)})
            .sort_values("Abs_Impact", ascending=False)
            .head(12)
            .reset_index(drop=True)
        )
        shap_out = impact_df[["Feature", "SHAP_Value"]]
    except Exception as e:
        shap_out = pd.DataFrame({"Feature": ["(SHAP error)"], "SHAP_Value": [str(e)]})

    summary = (
        f"Predicted Grade: {pred}\n"
        f"Model: {model_choice}\n"
        f"Confidence: {confidence:.2f}%\n"
        f"Derived Mental Fitness → Motivation_Score={motivation:.3f}, Focus_Score={focus:.3f}"
    )

    return summary, proba_df, shap_out


# -----------------------------------------------------------------------------
# Streamlit UI
# -----------------------------------------------------------------------------
st.set_page_config(page_title="Student Grade Predictor (MLR/RF + SHAP)", layout="wide")

st.title("🎓 Student Grade Predictor (Mental Fitness + Academic Performance)")
st.write(
    "Predict grades **A–F** using **MLR** or **Random Forest**, and view **SHAP** explanations.\n\n"
    "**Motivation** and **Focus** are computed automatically from your inputs."
)

colA, colB = st.columns([1, 2])
with colA:
    model_choice = st.radio("Select Model", ["MLR", "Random Forest"], index=1)

st.divider()

with st.expander("Student Profile", expanded=True):
    c1, c2, c3 = st.columns(3)
    with c1:
        gender = st.selectbox("Gender", GENDER_OPTS, index=0)
    with c2:
        age = st.number_input("Age", min_value=1, max_value=100, value=18, step=1)
    with c3:
        department = st.selectbox("Department", DEPT_OPTS, index=0)

with st.expander("Academic Inputs", expanded=True):
    r1c1, r1c2 = st.columns(2)
    with r1c1:
        attendance = st.number_input("Attendance (%)", value=75.0, step=1.0)
    with r1c2:
        study_hours = st.number_input("Study Hours per Week", value=10.0, step=1.0)

    r2c1, r2c2, r2c3 = st.columns(3)
    with r2c1:
        participation = st.number_input("Participation Score (0–10)", value=6.0, step=0.5)
    with r2c2:
        assignments = st.number_input("Assignments Avg (0–100)", value=70.0, step=1.0)
    with r2c3:
        quizzes = st.number_input("Quizzes Avg (0–100)", value=70.0, step=1.0)

    r3c1, r3c2, r3c3 = st.columns(3)
    with r3c1:
        midterm = st.number_input("Midterm Score (0–100)", value=70.0, step=1.0)
    with r3c2:
        final = st.number_input("Final Score (0–100)", value=70.0, step=1.0)
    with r3c3:
        projects = st.number_input("Projects Score (0–100)", value=70.0, step=1.0)

with st.expander("Mental Fitness + Context", expanded=True):
    m1, m2 = st.columns(2)
    with m1:
        stress = st.slider("Stress Level (1–10)", min_value=1, max_value=10, value=5, step=1)
    with m2:
        sleep = st.slider("Sleep Hours per Night", min_value=0.0, max_value=12.0, value=7.0, step=0.5)

    m3, m4 = st.columns(2)
    with m3:
        extracurricular = st.radio("Extracurricular Activities", YESNO, index=1, horizontal=True)
    with m4:
        internet = st.radio("Internet Access at Home", YESNO, index=0, horizontal=True)

    m5, m6 = st.columns(2)
    with m5:
        parent_edu = st.selectbox("Parent Education Level", PARENT_EDU_OPTS, index=0)
    with m6:
        income = st.selectbox("Family Income Level", INCOME_OPTS, index=0)

st.divider()

if st.button("Predict Grade", type="primary"):
    try:
        with st.spinner("Predicting..."):
            summary, proba_df, shap_df = run_prediction(
                model_choice=model_choice,
                gender=gender,
                age=int(age),
                department=department,
                attendance=float(attendance),
                study_hours=float(study_hours),
                participation=float(participation),
                assignments=float(assignments),
                quizzes=float(quizzes),
                midterm=float(midterm),
                final=float(final),
                projects=float(projects),
                extracurricular=extracurricular,
                internet_access=internet,
                parent_edu=parent_edu,
                income_level=income,
                stress_level=float(stress),
                sleep_hours=float(sleep),
            )

        st.subheader("Prediction")
        st.code(summary)

        left, right = st.columns(2)
        with left:
            st.subheader("Probabilities")
            st.dataframe(proba_df, use_container_width=True)

        with right:
            st.subheader("Top SHAP Features")
            st.dataframe(shap_df, use_container_width=True)

    except Exception as e:
        st.error(str(e))

st.caption(
    f"Project root: {ROOT}  |  Dataset: {DATA_PATH}  |  Models: "
    f"{'MLR ✅' if mlr_pipe is not None else 'MLR ❌'} / {'RF ✅' if rf_pipe is not None else 'RF ❌'}"
)
