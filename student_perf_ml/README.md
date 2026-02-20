# Student Grade Predictor

A machine learning project that predicts student academic grades (A-F) based on academic performance metrics and mental fitness indicators. The system uses **Multinomial Logistic Regression (MLR)** and **Random Forest** classifiers with **SHAP explainability** for interpretable predictions.

## Features

- **Multi-class Grade Prediction**: Predicts grades A, B, C, D, E, F based on student data
- **Dual Model Support**: Compare MLR and Random Forest models
- **SHAP Explanations**: Understand which factors drive predictions
- **Mental Fitness Metrics**: Includes engineered features (Motivation_Score, Focus_Score)
- **Interactive Web Apps**: Both Streamlit and Gradio interfaces available

## Project Structure

```
student-behaviour/
├── app/
│   ├── gradio_app.py          # Gradio web interface
│   └── streamlit_app.py       # Streamlit web interface
├── data/
│   ├── raw/                   # Original dataset
│   │   └── Students Performance Dataset.csv
│   └── processed/             # Cleaned and feature-engineered data
│       └── students_cleaned.csv
├── models/
│   ├── mlr_model.joblib       # Trained MLR pipeline
│   ├── rf_model.joblib        # Trained Random Forest pipeline
│   ├── mlr_metadata.json      # Feature metadata
│   ├── model_comparison.joblib # Model comparison metrics
│   └── preprocess_scaler.joblib
├── notebooks/
│   ├── 02_eda_preprocess.ipynb    # Data exploration & preprocessing
│   ├── 03_train_mlr.ipynb         # MLR model training
│   ├── 04_train_rf_compare.ipynb  # RF training & comparison
│   └── 05_shap_explainability.ipynb # SHAP analysis
├── README.md
└── requirements.txt
```

## Dataset

The dataset contains **5,000+ student records** with the following features:

### Input Features

| Category | Features |
|----------|----------|
| **Demographics** | Gender, Age, Department |
| **Academic Performance** | Attendance (%), Study Hours/Week, Participation Score, Assignments Avg, Quizzes Avg, Midterm Score, Final Score, Projects Score |
| **Contextual** | Extracurricular Activities, Internet Access at Home, Parent Education Level, Family Income Level |
| **Mental Fitness** | Stress Level (1-10), Sleep Hours per Night |
| **Engineered** | Motivation_Score, Focus_Score |

### Target Variable

- **Grade6**: Letter grades (A, B, C, D, E, F) derived from Total_Score

### Engineered Features

- **Motivation_Score**: `0.45 * study_normalized + 0.45 * participation_normalized + 0.10 * extracurricular_binary`
- **Focus_Score**: `0.55 * sleep_normalized + 0.45 * (1 - stress_normalized)`

## Installation

1. Clone the repository:
```bash
git clone <repository-url>
cd student-behaviour
```

2. Create a virtual environment (recommended):
```bash
python -m venv venv
# Windows
venv\Scripts\activate
# Linux/Mac
source venv/bin/activate
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

## Usage

### Training Models (Notebooks)

Run the notebooks in order:

1. **02_eda_preprocess.ipynb**: Loads raw data, performs EDA, creates engineered features, saves cleaned dataset
2. **03_train_mlr.ipynb**: Trains Multinomial Logistic Regression with class balancing
3. **04_train_rf_compare.ipynb**: Trains Random Forest and compares with MLR
4. **05_shap_explainability.ipynb**: Generates SHAP explanations for both models

### Running the Web Applications

#### Streamlit App
```bash
streamlit run app/streamlit_app.py
```

#### Gradio App
```bash
python app/gradio_app.py
```
The Gradio app will launch on `http://localhost:8502` with a shareable link.

## Models

### Multinomial Logistic Regression (MLR)
- Solver: L-BFGS
- Class weighting: Balanced
- Max iterations: 2000
- Preprocessing: StandardScaler (numeric) + OneHotEncoder (categorical)

### Random Forest
- Estimators: 400
- Class weighting: Balanced subsample
- Preprocessing: Passthrough (numeric) + OneHotEncoder (categorical)

## SHAP Explainability

The project uses SHAP (SHapley Additive exPlanations) for model interpretability:

- **MLR**: Uses `shap.LinearExplainer`
- **Random Forest**: Uses `shap.TreeExplainer`

Both apps display:
- Top contributing features for each prediction
- Feature impact direction (positive/negative)
- Confidence scores with probability distributions

## Class Imbalance Handling

Both models use class weighting to handle imbalanced grade distributions:
- MLR: `class_weight='balanced'`
- Random Forest: `class_weight='balanced_subsample'`

## Technologies Used

- **Python 3.10+**
- **pandas** & **numpy**: Data manipulation
- **scikit-learn**: ML models and preprocessing
- **SHAP**: Model explainability
- **Streamlit**: Interactive web dashboard
- **Gradio**: Alternative web interface
- **joblib**: Model serialization
- **matplotlib**: Visualization

## License

This project is for educational purposes.

## Contributing

1. Fork the repository
2. Create a feature branch
3. Commit your changes
4. Push to the branch
5. Open a Pull Request
