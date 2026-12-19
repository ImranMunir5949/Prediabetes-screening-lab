# Prediabetes Screening Lab

![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-F7931E?logo=scikitlearn&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-API-009688?logo=fastapi&logoColor=white)
![React](https://img.shields.io/badge/React-18-61DAFB?logo=react&logoColor=black)
![Vite](https://img.shields.io/badge/Vite-5-646CFF?logo=vite&logoColor=white)

An end-to-end machine learning project that estimates whether a person's health survey answers look
**Normal**, **Prediabetes** or **Diabetes**. It covers the whole path: exploratory analysis, six classifiers,
three regressors, PCA, clustering, anomaly detection, a FastAPI server and a React app.

> [!WARNING]
> **Educational project, not a diagnosis.** Prediabetes and diabetes are diagnosed by a doctor with lab tests
> (HbA1c, fasting glucose, OGTT).

> [!IMPORTANT]
> **The results in this repo come from synthetic demo data.** The generator copies the column layout of the CDC BRFSS 2015
> file on Kaggle, which is not included here. [Add the real CSV](#use-the-real-dataset) and retrain to get real-world numbers.

![Screening form on the left; predicted class, probabilities, risk score, cluster and PCA position on the right](docs/images/app-screening.png)

## Contents

[Features](#features) · [How it works](#how-it-works) · [Quick start](#quick-start) · [Real dataset](#use-the-real-dataset) ·
[Results](#results) · [API](#api) · [Input features](#input-features) · [Project structure](#project-structure) ·
[Topics covered](#topics-covered) · [Limitations](#limitations)

## Features

- **Screening form:** enter survey answers and get class probabilities, a 0–100 risk score, an unusual-record flag, the most similar cluster and a position on the PCA map.
- **Works without the server:** if the API is off, the app runs an exported Logistic Regression in the browser.
- **Results explorer:** model comparison, confusion matrices, feature importance, a worked Bayes example and a gallery of 24 plots.
- **One feature pipeline:** training and the API both use [`ml/features.py`](ml/features.py), so features are built the same way in each.
- **Runs without a download:** if the Kaggle file is missing, training uses generated data and the app labels it clearly.

## How it works

```mermaid
flowchart LR
    A["Kaggle CSV<br/>or synthetic data"] --> B["train_prediabetes.py<br/>EDA, training, evaluation"]
    F["ml/features.py"] --> B
    F --> D
    B --> C["artifacts/models<br/>.joblib files"]
    B --> E["web/public<br/>JSON and plots"]
    C --> D["FastAPI server"]
    D -->|"best classifier"| G["React app"]
    E -->|"results and<br/>offline model"| G
```

The two modes use different models, so their predictions can differ:

| Mode | Classifier | Risk score | Unusual-record check |
|---|---|---|---|
| API running | Best macro-F1 model (currently Random Forest) | Best regressor (currently Random Forest) | Isolation Forest |
| API off | Logistic Regression | Linear Regression | z-score above 3 |

## Quick start

**You need:** Python 3.11 and Node.js 18 or newer.

### See the app only

The results and the browser model are already in the repo, so this needs no Python.

```bash
git clone https://github.com/ImranMunir5949/Prediabetes-screening-lab.git
cd Prediabetes-screening-lab/web
npm install
npm run dev
```

Open <http://localhost:5173>.

### Run the full project

From the repo root, create an environment and install the packages:

```bash
python -m venv .venv
source .venv/bin/activate        # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Train first. The trained `.joblib` models are not stored in Git, and the API needs them.

```bash
python train_prediabetes.py
uvicorn api.main:app --reload --port 8000
```

Then start the web app in a second terminal with `cd web`, `npm install` and `npm run dev`.
To use another API address, set `VITE_API_URL` before `npm run dev`; the API only accepts browser requests from the
local addresses listed in [`api/main.py`](api/main.py).

## Use the real dataset

[Diabetes Health Indicators Dataset](https://www.kaggle.com/datasets/alexteboul/diabetes-health-indicators-dataset) on Kaggle (CC0),
file `diabetes_012_health_indicators_BRFSS2015.csv`: 253,680 survey responses and 21 features.

1. Download it from the Kaggle page, or with the Kaggle CLI once your API token is set up:

   ```bash
   kaggle datasets download -d alexteboul/diabetes-health-indicators-dataset -p data/raw --unzip
   ```

2. Check that the CSV is in `data/raw/`.
3. Run `python train_prediabetes.py`, or add `--sample 80000` for a faster run.

Training replaces the metrics, plots and browser model, and the app's "synthetic" label disappears.
To train on Kaggle instead, use [`notebooks/prediabetes_kaggle.ipynb`](notebooks/prediabetes_kaggle.ipynb).

## Results

**Synthetic data:** 59,051 rows after removing duplicates, split 80/20 with the class shares kept equal.

### Classification

| Model | Accuracy | Macro F1 | Prediabetes recall | ROC-AUC |
|---|---:|---:|---:|---:|
| **Random Forest** (selected) | 0.765 | **0.450** | 0.014 | 0.714 |
| Logistic Regression | 0.628 | 0.435 | 0.244 | 0.729 |
| SVM (linear) | 0.642 | 0.434 | 0.190 | **0.731** |
| Decision Tree (depth 3) | 0.676 | 0.430 | 0.138 | 0.696 |
| KNN (k = 5) | 0.690 | 0.419 | 0.063 | 0.656 |
| Naive Bayes | 0.599 | 0.416 | **0.262** | 0.702 |
| *Always answer "Normal"* | *0.829* | *0.302* | *0.000* | *0.500* |

- **Accuracy is misleading here.** About 83% of rows are Normal, so always answering "Normal" beats every model on accuracy. Models are ranked by macro F1, which weights the three classes equally.
- **The selected model almost never finds prediabetes.** Random Forest caught 5 of 348 cases. Logistic Regression caught 85 and Naive Bayes 91, which makes them better suited to screening.
- **No model is strong on prediabetes.** It is about 3% of the rows and sits between the other two classes.

![Accuracy, macro F1 and prediabetes recall for each classifier](artifacts/plots/model_comparison.png)

### Risk score

The data has no glucose or HbA1c column, so the regressors predict the 0/1/2 class label as a number, scaled to 0–100.
Treat it as a ranking, not a lab value or a probability.

| Model | RMSE | MAE | R² |
|---|---:|---:|---:|
| **Random Forest Regressor** (selected) | **0.624** | **0.404** | **0.216** |
| Linear Regression | 0.630 | 0.449 | 0.202 |
| Decision Tree Regressor | 0.632 | 0.407 | 0.195 |

### Patterns in the data

| Method | Finding |
|---|---|
| PCA | 15 of 25 components are needed to keep 80% of the variance |
| K-Means (k = 3) | The older, high blood pressure, high cholesterol group has 30.9% diabetes; the healthiest group has 5.2%. Silhouette is only 0.108, so the groups overlap |
| Isolation Forest | Flagged 131 test records (1.1%); 45% of them are in the Diabetes class |

| Feature importance | PCA map |
|---|---|
| ![Random Forest feature importance, led by age and BMI](artifacts/plots/rf_feature_importance.png) | ![Test records on the first two principal components, with classes overlapping](artifacts/plots/pca_scatter_2d.png) |

<details>
<summary>Model comparison screen in the app</summary>

![Model comparison tab with classifier and regression tables](docs/images/app-model-comparison.png)

</details>

## API

Interactive docs are at <http://localhost:8000/docs> while the server runs.

| Method | Path | Returns |
|---|---|---|
| GET | `/health` | Status, loaded models and data source |
| GET | `/metrics` | All training metrics |
| GET | `/samples` | Eight scored test records |
| POST | `/predict` | Class, probabilities, risk score, anomaly flag, PCA position and cluster |

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"HighBP":1,"HighChol":1,"BMI":31,"Smoker":0,"PhysActivity":0,"Fruits":1,"Veggies":1,"GenHlth":3,"MentHlth":2,"PhysHlth":5,"Sex":1,"Age":9,"Education":5,"Income":6}'
```

Fields left out here, such as `Stroke`, use their defaults. Values outside the valid range return a 422 error.

## Input features

<details>
<summary>All 21 survey features and 4 engineered features</summary>

| Feature | Meaning | Values |
|---|---|---|
| `HighBP`, `HighChol` | Told they have high blood pressure / high cholesterol | 0 no, 1 yes |
| `CholCheck` | Cholesterol checked in the last 5 years | 0 / 1 |
| `BMI` | Body mass index | 12–98 (limited to 60 for modelling) |
| `Smoker` | Smoked at least 100 cigarettes in their life | 0 / 1 |
| `Stroke`, `HeartDiseaseorAttack` | Ever had a stroke / heart disease or heart attack | 0 / 1 |
| `PhysActivity` | Exercise in the last 30 days, not counting work | 0 / 1 |
| `Fruits`, `Veggies` | Eats them at least once a day | 0 / 1 |
| `HvyAlcoholConsump` | Heavy drinking | 0 / 1 |
| `AnyHealthcare` | Has any health coverage | 0 / 1 |
| `NoDocbcCost` | Skipped a doctor because of cost | 0 / 1 |
| `GenHlth` | General health | 1 excellent – 5 poor |
| `MentHlth`, `PhysHlth` | Bad mental / physical health days in the last 30 | 0–30 |
| `DiffWalk` | Serious difficulty walking or climbing stairs | 0 / 1 |
| `Sex` | Sex | 0 female, 1 male |
| `Age` | Age band | 1 (18–24) – 13 (80+) |
| `Education` | Education level | 1–6 |
| `Income` | Household income band | 1 (under $10k) – 8 ($75k+) |

| Engineered feature | Calculation |
|---|---|
| `BMI_cat` | 0 below 25, 1 below 30, 2 below 40, 3 otherwise |
| `CardioRisk` | `HighBP + HighChol + HeartDiseaseorAttack + Stroke` |
| `LifestyleScore` | `PhysActivity + Fruits + Veggies - Smoker - HvyAlcoholConsump` |
| `HealthBurden` | `(PhysHlth + MentHlth) / 60` |

**Target, `Diabetes_012`:** 0 = no diabetes or only during pregnancy, 1 = prediabetes, 2 = diabetes.

</details>

## Project structure

```text
├── train_prediabetes.py    Full training pipeline
├── ml/
│   ├── features.py         Features shared by training and the API
│   └── synthetic.py        Demo data generator
├── api/main.py             FastAPI server
├── web/                    React and Vite app
│   ├── src/components/     Form, result and insights screens
│   ├── src/lib/            API client and in-browser model
│   └── public/             JSON and plots written by training
├── artifacts/              Metrics, tables, plots and model metadata
├── notebooks/              Kaggle notebook
├── docs/                   Guides and screenshots
└── data/raw/               Put the Kaggle CSV here (ignored by Git)
```

## Topics covered

| Topic | Where to look |
|---|---|
| EDA, statistics, probability and Bayes | Script section 1, `eda_*` plots |
| Linear regression | Section 2b, `reg_linear_score_by_class.png` |
| Logistic regression | Section 3 |
| SVM: linear and RBF kernels | Section 4 |
| KNN: choosing K and the distance metric | Section 5, `knn_k_selection.png` |
| Naive Bayes | Section 6 |
| Decision trees and overfitting | Section 7, `dt_*` plots |
| Random forest | Section 8, `rf_feature_importance.png` |
| PCA | Section 9, `pca_*` plots |
| K-Means and hierarchical clustering | Section 10, `kmeans_*` plots, `hier_dendrogram.png` |
| Anomaly detection: Isolation Forest, LOF, z-score | Section 11, `anomaly_pca.png` |

Guides in Roman Urdu: [viva preparation](docs/VIVA_GUIDE_RU.md) and [Git basics](docs/GIT_GUIDE.md).

## Limitations

- The published metrics describe generated data and say nothing about accuracy on real people.
- The real dataset is also self-reported and has no lab values. People with undiagnosed prediabetes may be labelled Normal.
- The decision tree depth, the SVM kernel and the final model were chosen using test-set scores, so those scores are slightly optimistic. Cross-validation on the training set would fix this.
- Probabilities are not calibrated. Class balancing raises the two rarer classes, so do not read them as a person's actual chance of disease.
- The survey is a single snapshot, so it cannot show what causes diabetes.
