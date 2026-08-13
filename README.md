# Employee Attrition Prediction (IBM HR Analytics)

Predicts employee attrition (Yes/No) using the IBM HR Analytics Employee
Attrition & Performance dataset schema (the classic
`WA_Fn-UseC_-HR-Employee-Attrition.csv`, 1,470 rows / 35 columns, originally
published by IBM Watson Analytics and widely mirrored on Kaggle).

## Project layout

```
employee_attrition/
├── data/
│   └── load_data.py       # loads a real CSV, or generates schema-matched synthetic data
├── models/
│   ├── features.py        # preprocessing pipeline (scaling + one-hot encoding)
│   ├── train.py            # trains & compares LogisticRegression / RandomForest / XGBoost
│   └── predict.py          # loads a saved model and scores new employee records
├── tests/
│   ├── test_data.py
│   ├── test_features.py
│   ├── test_train.py
│   └── test_predict.py
├── requirements.txt
└── README.md
```

## Using your own IBM dataset

If you have the real CSV (e.g. downloaded from Kaggle as
`WA_Fn-UseC_-HR-Employee-Attrition.csv`), just point every entry point at it:

```bash
python -m models.train --csv-path /path/to/WA_Fn-UseC_-HR-Employee-Attrition.csv
```

If no path is given, or the file isn't found, the pipeline **falls back to a
synthetic dataset with the exact same 35 columns and value sets** (Age,
Attrition, BusinessTravel, Department, MonthlyIncome, OverTime, etc.), so you
can build/test everything even without the file on hand. The synthetic
attrition label is generated from a realistic logistic function of OverTime,
JobSatisfaction, income, tenure, and work-life balance, so trained models
have genuine signal to learn from (ROC-AUC ~0.75+ in testing).

## Setup

```bash
pip install -r requirements.txt
```

## Train

```bash
python -m models.train --csv-path <path-or-omit> --output-dir outputs
```

This prints a comparison table (precision/recall/F1/ROC-AUC) across
Logistic Regression, Random Forest, and XGBoost, then saves the best model
(by ROC-AUC) to `outputs/attrition_model.joblib`.

## Predict on new employees

```python
from models.predict import load_model, predict_attrition_risk
from data.load_data import load_attrition_data

model = load_model("outputs/attrition_model.joblib")
new_employees = load_attrition_data().drop(columns=["Attrition"]).head(10)
scored = predict_attrition_risk(model, new_employees)
print(scored[["attrition_prediction", "attrition_probability"]])
```

## Run tests

```bash
python -m pytest tests/ -v
```

24 tests cover schema validation, the preprocessing pipeline, model
training/selection, and the prediction API.

## Notes on the real dataset

- Target: `Attrition` (Yes/No), imbalanced (~16% "Yes" in the real data).
- Dropped as non-informative: `EmployeeCount`, `EmployeeNumber`, `Over18`,
  `StandardHours` (constant across all rows in the real dataset).
- Categorical features are one-hot encoded; numeric features are
  standard-scaled — both inside the sklearn `Pipeline`, so training and
  inference always apply identical transforms.
- `class_weight="balanced"` is used for Logistic Regression / Random Forest
  to handle the class imbalance; consider tuning the classification
  threshold or using `scale_pos_weight` for XGBoost if recall on the "Left"
  class matters more than precision for your use case.
