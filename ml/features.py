"""
Shared feature logic for training AND inference (API).
Same function on both sides = no train/serve skew.

Dataset: Kaggle `alexteboul/diabetes-health-indicators-dataset`
File:    diabetes_012_health_indicators_BRFSS2015.csv  (253,680 rows, 21 features)
Target:  Diabetes_012 -> 0 = no diabetes (or only during pregnancy), 1 = prediabetes, 2 = diabetes

NOTE: BRFSS is a telephone SURVEY. There is no Glucose / HbA1c lab column.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

TARGET = "Diabetes_012"
CLASS_NAMES = ["Normal", "Prediabetes", "Diabetes"]

RAW_FEATURES = [
    "HighBP", "HighChol", "CholCheck", "BMI", "Smoker", "Stroke",
    "HeartDiseaseorAttack", "PhysActivity", "Fruits", "Veggies",
    "HvyAlcoholConsump", "AnyHealthcare", "NoDocbcCost", "GenHlth",
    "MentHlth", "PhysHlth", "DiffWalk", "Sex", "Age", "Education", "Income",
]
BINARY_FEATURES = [
    "HighBP", "HighChol", "CholCheck", "Smoker", "Stroke", "HeartDiseaseorAttack",
    "PhysActivity", "Fruits", "Veggies", "HvyAlcoholConsump", "AnyHealthcare",
    "NoDocbcCost", "DiffWalk", "Sex",
]
ENGINEERED = ["BMI_cat", "CardioRisk", "LifestyleScore", "HealthBurden"]
MODEL_FEATURES = RAW_FEATURES + ENGINEERED

# Valid ranges (from the BRFSS codebook) - used by API validation and the React form
RANGES = {
    "BMI": (12, 98), "GenHlth": (1, 5), "MentHlth": (0, 30), "PhysHlth": (0, 30),
    "Age": (1, 13), "Education": (1, 6), "Income": (1, 8),
}
BMI_CLIP = (12.0, 60.0)  # modelling clip, disclosed in notes (extreme BMI values = data-entry style outliers)

# BRFSS age code -> lower bound of 5-year band (code 1 = 18-24, 13 = 80+)
AGE_CODE_LOWER = {1: 18, 2: 25, 3: 30, 4: 35, 5: 40, 6: 45, 7: 50, 8: 55, 9: 60, 10: 65, 11: 70, 12: 75, 13: 80}


def age_years_to_code(age: float) -> int:
    """Convert real age in years to the BRFSS 1-13 age code."""
    code = 1
    for c, lower in AGE_CODE_LOWER.items():
        if age >= lower:
            code = c
    return code


def engineer(df: pd.DataFrame) -> pd.DataFrame:
    """Add engineered features. Input needs RAW_FEATURES columns."""
    out = df[RAW_FEATURES].astype(float).copy()
    out["BMI"] = out["BMI"].clip(*BMI_CLIP)
    # WHO BMI category: 0 under/normal (<25), 1 overweight, 2 obese I-II, 3 obese III (>=40)
    out["BMI_cat"] = np.select([out["BMI"] < 25, out["BMI"] < 30, out["BMI"] < 40], [0, 1, 2], 3).astype(float)
    # Count of cardiovascular risk flags (0-4)
    out["CardioRisk"] = out["HighBP"] + out["HighChol"] + out["HeartDiseaseorAttack"] + out["Stroke"]
    # Healthy habits minus unhealthy habits (-2..3)
    out["LifestyleScore"] = (out["PhysActivity"] + out["Fruits"] + out["Veggies"]
                             - out["Smoker"] - out["HvyAlcoholConsump"])
    # Bad physical + mental health days, scaled 0..1
    out["HealthBurden"] = (out["PhysHlth"] + out["MentHlth"]) / 60.0
    return out[MODEL_FEATURES]
