import numpy as np
import pandas as pd
import joblib
from pathlib import Path

import gradio as gr
import shap

# -----------------------------------------------------------------------------
# Project paths (robust for "drop-in and run")
# -----------------------------------------------------------------------------
def find_project_root() -> Path:
    """
    Assumes this file lives at: <project_root>/app/gradio_app.py
    If you place it elsewhere, it will still try to locate the project root.
    """
    here = Path(__file__).resolve()
    # common: project_root/app/gradio_app.py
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
# Load artifacts
# -----------------------------------------------------------------------------
if not DATA_PATH.exists():
    # fallback for sandbox testing
    fallback = Path("/mnt/data/students_cleaned.csv")
    if fallback.exists():
        DATA_PATH = fallback

df = pd.read_csv(DATA_PATH)

mlr_pipe = joblib.load(MLR_PATH) if MLR_PATH.exists() else None
rf_pipe = joblib.load(RF_PATH) if RF_PATH.exists() else None

if mlr_pipe is None and rf_pipe is None:
    raise FileNotFoundError(
        "No models found. Please run notebooks 03_train_mlr.ipynb and 04_train_rf_compare.ipynb "
        "to generate models/mlr_model.joblib and models/rf_model.joblib."
    )

TARGET = "Grade6" if "Grade6" in df.columns else "Grade"
if TARGET not in df.columns:
    raise ValueError(f"Target column not found in dataset. Expected '{TARGET}' or 'Grade'.")

# Feature columns = everything except target
FEATURE_COLS = [c for c in df.columns if c != TARGET]

# -----------------------------------------------------------------------------
# Utility: feature engineering used during preprocessing
# (Motivation_Score and Focus_Score) — computed from inputs using dataset min/max
# -----------------------------------------------------------------------------
def _minmax(value: float, col: str) -> float:
    cmin = float(df[col].min())
    cmax = float(df[col].max())
    return float((value - cmin) / (cmax - cmin + 1e-9))

def compute_motivation_focus(study_hours: float, participation: float, extracurricular_yes: bool,
                             stress_level: float, sleep_hours: float) -> tuple[float, float]:
    """
    Mirrors the logic used in preprocessing notebook:
      Motivation = 0.45*study_n + 0.45*part_n + 0.10*extra_bin
      Focus      = 0.55*sleep_n + 0.45*(1 - stress_n)
    where *_n are min-max normalized using dataset statistics.
    """
    extra_bin = 1.0 if extracurricular_yes else 0.0
    study_n = _minmax(study_hours, "Study_Hours_per_Week")
    part_n  = _minmax(participation, "Participation_Score")
    stress_n = _minmax(stress_level, "Stress_Level (1-10)")
    sleep_n  = _minmax(sleep_hours, "Sleep_Hours_per_Night")

    motivation = np.clip(0.45*study_n + 0.45*part_n + 0.10*extra_bin, 0, 1)
    focus      = np.clip(0.55*sleep_n + 0.45*(1 - stress_n), 0, 1)
    return float(motivation), float(focus)

# -----------------------------------------------------------------------------
# SHAP explainers (initialized lazily for speed)
# -----------------------------------------------------------------------------
_mlr_explainer = None
_rf_explainer = None

def _get_transformed_with_names(pipe, X_df):
    pre = pipe.named_steps["preprocess"]
    X_t = pre.transform(X_df)
    try:
        names = pre.get_feature_names_out()
        names = [str(n) for n in names]
    except Exception:
        names = [f"f{i}" for i in range(X_t.shape[1])]
    return X_t, names

def get_mlr_explainer():
    global _mlr_explainer
    if mlr_pipe is None:
        return None
    if _mlr_explainer is not None:
        return _mlr_explainer

    bg = df[FEATURE_COLS].sample(n=min(300, len(df)), random_state=42)
    bg_t, _ = _get_transformed_with_names(mlr_pipe, bg)

    clf = mlr_pipe.named_steps["clf"]
    _mlr_explainer = shap.LinearExplainer(clf, bg_t)
    return _mlr_explainer

def get_rf_explainer():
    global _rf_explainer
    if rf_pipe is None:
        return None
    if _rf_explainer is not None:
        return _rf_explainer

    bg = df[FEATURE_COLS].sample(n=min(300, len(df)), random_state=42)
    bg_t, feat_names = _get_transformed_with_names(rf_pipe, bg)

    clf = rf_pipe.named_steps["clf"]
    _rf_explainer = shap.TreeExplainer(clf, data=bg_t, feature_names=feat_names)
    return _rf_explainer

# -----------------------------------------------------------------------------
# Dynamic dropdown options from dataset (safe and consistent)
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
# Prediction function
# -----------------------------------------------------------------------------
def predict(
    model_choice,
    gender, age, department,
    attendance, study_hours,
    participation, assignments, quizzes,
    midterm, final, projects,
    extracurricular, internet_access,
    parent_edu, income_level,
    stress_level, sleep_hours
):
    extra_yes = (extracurricular == "Yes")
    motivation, focus = compute_motivation_focus(
        study_hours=study_hours,
        participation=participation,
        extracurricular_yes=extra_yes,
        stress_level=stress_level,
        sleep_hours=sleep_hours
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
        raise gr.Error(f"{model_choice} model not found. Train and save it in models/ first.")

    pred = pipe.predict(x)[0]
    proba = pipe.predict_proba(x)[0]
    classes = list(pipe.named_steps["clf"].classes_)

    proba_df = pd.DataFrame({"Grade": classes, "Probability": proba}).sort_values("Probability", ascending=False)
    confidence = float(proba_df.iloc[0]["Probability"]) * 100.0

    # SHAP (top features)
    try:
        x_t, feat_names = _get_transformed_with_names(pipe, x)

        if model_choice == "MLR":
            explainer = get_mlr_explainer()
        else:
            explainer = get_rf_explainer()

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

        impact_df = pd.DataFrame({
            "Feature": feat_names,
            "SHAP_Value": sv,
            "Abs_Impact": np.abs(sv),
        }).sort_values("Abs_Impact", ascending=False).head(12)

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
# Gradio UI
# -----------------------------------------------------------------------------
with gr.Blocks(title="Student Grade Predictor (MLR / RF + SHAP)") as demo:
    gr.Markdown(
        "# 🎓 Student Grade Predictor (Mental Fitness + Academic Performance)\n"
        "Predict grades **A–F** using **MLR** or **Random Forest**, and view **SHAP** explanations.\n\n"
        "**Motivation** and **Focus** are computed automatically from your inputs."
    )

    with gr.Row():
        model_choice = gr.Radio(["MLR", "Random Forest"], value="Random Forest", label="Select Model")

    with gr.Accordion("Student Profile", open=True):
        with gr.Row():
            gender = gr.Dropdown(GENDER_OPTS, value=GENDER_OPTS[0], label="Gender")
            age = gr.Number(value=18, label="Age", precision=0)
            dept = gr.Dropdown(DEPT_OPTS, value=DEPT_OPTS[0], label="Department")

    with gr.Accordion("Academic Inputs", open=True):
        with gr.Row():
            attendance = gr.Number(value=75, label="Attendance (%)")
            study_hours = gr.Number(value=10, label="Study Hours per Week")
        with gr.Row():
            participation = gr.Number(value=6, label="Participation Score (0–10)")
            assignments = gr.Number(value=70, label="Assignments Avg (0–100)")
            quizzes = gr.Number(value=70, label="Quizzes Avg (0–100)")
        with gr.Row():
            midterm = gr.Number(value=70, label="Midterm Score (0–100)")
            final = gr.Number(value=70, label="Final Score (0–100)")
            projects = gr.Number(value=70, label="Projects Score (0–100)")

    with gr.Accordion("Mental Fitness + Context", open=True):
        with gr.Row():
            stress = gr.Slider(1, 10, value=5, step=1, label="Stress Level (1–10)")
            sleep = gr.Slider(0, 12, value=7, step=0.5, label="Sleep Hours per Night")
        with gr.Row():
            extracurricular = gr.Radio(YESNO, value="No", label="Extracurricular Activities")
            internet = gr.Radio(YESNO, value="Yes", label="Internet Access at Home")
        with gr.Row():
            parent_edu = gr.Dropdown(PARENT_EDU_OPTS, value=PARENT_EDU_OPTS[0], label="Parent Education Level")
            income = gr.Dropdown(INCOME_OPTS, value=INCOME_OPTS[0], label="Family Income Level")

    btn = gr.Button("Predict Grade")

    out_text = gr.Textbox(label="Prediction", lines=4)
    out_probs = gr.Dataframe(label="Probabilities", interactive=False)
    out_shap = gr.Dataframe(label="Top SHAP Features", interactive=False)

    btn.click(
        fn=predict,
        inputs=[
            model_choice,
            gender, age, dept,
            attendance, study_hours,
            participation, assignments, quizzes,
            midterm, final, projects,
            extracurricular, internet,
            parent_edu, income,
            stress, sleep,
        ],
        outputs=[out_text, out_probs, out_shap],
    )

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=8502, share=True)
