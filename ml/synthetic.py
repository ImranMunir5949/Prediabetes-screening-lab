"""
SYNTHETIC fallback generator - same 22-column schema as the real Kaggle file.

Used ONLY when data/raw/diabetes_012_health_indicators_BRFSS2015.csv is missing,
so the full pipeline + React demo can run offline. Metrics on synthetic data are
NOT real-world results. Every artifact is tagged with data_source="synthetic_demo".

Marginal rates roughly follow BRFSS 2015 (about 84% / 2% / 14% for classes 0/1/2).
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def make_synthetic(n: int = 60_000, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    age_p = np.array([2.2, 3.0, 4.4, 5.4, 6.4, 7.8, 10.4, 12.1, 13.1, 12.7, 9.3, 6.3, 6.9])
    age = rng.choice(np.arange(1, 14), size=n, p=age_p / age_p.sum())
    sex = rng.binomial(1, 0.44, n)
    edu = rng.choice(np.arange(1, 7), size=n, p=[0.001, 0.016, 0.037, 0.247, 0.276, 0.423])
    inc = np.clip(np.round(rng.normal(5.2 + 0.35 * (edu - 4.5), 1.9)), 1, 8).astype(int)

    bmi = np.clip(np.round(np.exp(rng.normal(3.30 + 0.004 * age, 0.20, n))), 12, 98)
    # a few extreme BMI values like the real file (BMI up to 98)
    idx = rng.choice(n, size=max(1, n // 400), replace=False)
    bmi[idx] = rng.integers(55, 99, size=idx.size)

    def logit(p): return 1 / (1 + np.exp(-p))
    high_bp = rng.binomial(1, logit(-3.2 + 0.28 * age + 0.07 * (bmi - 28)))
    high_chol = rng.binomial(1, logit(-2.3 + 0.20 * age + 0.03 * (bmi - 28) + 0.5 * high_bp))
    chol_check = rng.binomial(1, logit(2.6 + 0.15 * age))
    smoker = rng.binomial(1, logit(-0.6 + 0.04 * age - 0.15 * (edu - 4)))
    phys_act = rng.binomial(1, logit(1.9 - 0.04 * (bmi - 28) - 0.06 * age + 0.15 * (inc - 5)))
    fruits = rng.binomial(1, logit(0.4 + 0.25 * phys_act + 0.08 * (edu - 4)))
    veggies = rng.binomial(1, logit(1.4 + 0.3 * phys_act + 0.1 * (edu - 4)))
    hvy_alc = rng.binomial(1, logit(-2.9 - 0.03 * age))
    any_hc = rng.binomial(1, logit(2.8 + 0.2 * (inc - 5)))
    no_doc = rng.binomial(1, logit(-2.3 - 0.3 * (inc - 5)))
    stroke = rng.binomial(1, logit(-5.2 + 0.22 * age + 0.6 * high_bp))
    heart = rng.binomial(1, logit(-4.6 + 0.25 * age + 0.6 * high_bp + 0.5 * high_chol + 0.5 * smoker))
    gen = np.clip(np.round(rng.normal(2.1 + 0.05 * (bmi - 28) + 0.4 * high_bp + 0.6 * heart
                                      - 0.4 * phys_act - 0.12 * (inc - 5), 0.9)), 1, 5).astype(int)
    diff_walk = rng.binomial(1, logit(-3.6 + 0.7 * (gen - 2) + 0.12 * age + 0.03 * (bmi - 28)))
    phys_h = np.where(rng.random(n) < logit(-1.6 + 0.7 * (gen - 2)), rng.integers(1, 31, n), 0)
    ment_h = np.where(rng.random(n) < logit(-1.3 + 0.2 * (gen - 2) - 0.1 * (inc - 5)), rng.integers(1, 31, n), 0)

    # latent diabetes risk -> ordinal class (0 normal, 1 prediabetes, 2 diabetes)
    risk = (0.085 * (np.clip(bmi, 12, 60) - 28) + 0.22 * age + 0.75 * high_bp + 0.55 * high_chol
            + 0.45 * (gen - 2) + 0.35 * heart + 0.25 * diff_walk - 0.12 * phys_act
            - 0.08 * (inc - 5) + 0.25 * sex + 0.9 * chol_check - 0.7 * hvy_alc
            + rng.logistic(0, 1.0, n))
    t1, t2 = np.quantile(risk, [0.842, 0.861])  # 84.2% normal, ~1.9% prediabetes, ~13.9% diabetes
    y = np.where(risk < t1, 0, np.where(risk < t2, 1, 2))
    # prediabetes in survey data is noisy: move some cases across the boundary
    flip = rng.random(n) < 0.012
    y[flip & (y == 0)] = 1

    return pd.DataFrame({
        "Diabetes_012": y.astype(float), "HighBP": high_bp, "HighChol": high_chol, "CholCheck": chol_check,
        "BMI": bmi, "Smoker": smoker, "Stroke": stroke, "HeartDiseaseorAttack": heart,
        "PhysActivity": phys_act, "Fruits": fruits, "Veggies": veggies, "HvyAlcoholConsump": hvy_alc,
        "AnyHealthcare": any_hc, "NoDocbcCost": no_doc, "GenHlth": gen, "MentHlth": ment_h,
        "PhysHlth": phys_h, "DiffWalk": diff_walk, "Sex": sex, "Age": age, "Education": edu, "Income": inc,
    }).astype(float)
