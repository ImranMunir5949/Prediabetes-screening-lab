"""
train_prediabetes.py - End-to-end Prediabetes ML pipeline (educational screening project)

DISCLAIMER: Educational / screening ML project only. NOT a clinical diagnosis tool.
            Prediabetes/diabetes is diagnosed by lab tests (HbA1c, fasting glucose, OGTT) and a doctor.

Dataset (Kaggle): alexteboul/diabetes-health-indicators-dataset
  file  : diabetes_012_health_indicators_BRFSS2015.csv
  target: Diabetes_012  (0 = no diabetes, 1 = prediabetes, 2 = diabetes)
  Download:
    pip install kaggle            # put kaggle.json in ~/.kaggle/ (chmod 600)
    kaggle datasets download -d alexteboul/diabetes-health-indicators-dataset -p data/raw --unzip

If the CSV is missing, a SYNTHETIC dataset with the same schema is generated (clearly tagged).

Run:
  python train_prediabetes.py                 # auto: real CSV if present, else synthetic
  python train_prediabetes.py --sample 80000  # subsample real data for a faster run
  python train_prediabetes.py --csv /kaggle/input/diabetes-health-indicators-dataset/diabetes_012_health_indicators_BRFSS2015.csv
Outputs:
  artifacts/metrics.json, artifacts/model_comparison.csv, artifacts/sample_predictions.json,
  artifacts/browser_model.json, artifacts/models/*.joblib, artifacts/plots/*.png
  (JSON + plots are also copied to web/public/ for the React app)

Topics covered (section numbers match the project brief):
  1 EDA/stats/probability   2 Lifecycle + Linear Regression   3 Logistic Regression
  4 SVM   5 KNN   6 Naive Bayes   7 Decision Tree (clf + reg)   8 Random Forest
  9 PCA   10 K-Means + Hierarchical   11 Anomaly detection   (12 Git -> docs/GIT_GUIDE.md)
"""
from __future__ import annotations

import argparse
import json
import shutil
import time
import warnings
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats
from scipy.cluster.hierarchy import dendrogram, fcluster, linkage
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest, RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix, f1_score,
                             mean_absolute_error, mean_squared_error, precision_score, r2_score,
                             recall_score, roc_auc_score, silhouette_score)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier, LocalOutlierFactor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor, plot_tree

from ml.features import (BINARY_FEATURES, CLASS_NAMES, MODEL_FEATURES, RAW_FEATURES, TARGET,
                         engineer)
from ml.synthetic import make_synthetic

warnings.filterwarnings("ignore")
ROOT = Path(__file__).parent
RAW_CSV = ROOT / "data/raw/diabetes_012_health_indicators_BRFSS2015.csv"
ART = ROOT / "artifacts"
PLOTS = ART / "plots"
MODELS = ART / "models"
SEED = 42
PALETTE = {"Normal": "#3F8F86", "Prediabetes": "#C39A1E", "Diabetes": "#8A4B2A"}
INK = "#1F2A44"
plt.rcParams.update({"figure.dpi": 110, "axes.edgecolor": INK, "axes.labelcolor": INK,
                     "xtick.color": INK, "ytick.color": INK, "axes.titleweight": "bold",
                     "axes.spines.top": False, "axes.spines.right": False})


def savefig(name: str) -> str:
    path = PLOTS / f"{name}.png"
    plt.tight_layout()
    plt.savefig(path, bbox_inches="tight")
    plt.close()
    return path.name


def balanced_subsample(X, y, per_class: int, seed=SEED):
    """Random UNDERsampling: at most `per_class` rows per class (imbalance handling + speed)."""
    rng = np.random.default_rng(seed)
    idx = np.concatenate([rng.choice(np.where(y == c)[0], min(per_class, (y == c).sum()), replace=False)
                          for c in np.unique(y)])
    rng.shuffle(idx)
    return X[idx], y[idx]


def clf_metrics(name, model, X_test, y_test, train_rows, seconds, plots):
    """Common evaluation for every classifier + confusion-matrix plot."""
    pred = model.predict(X_test)
    proba = model.predict_proba(X_test) if hasattr(model, "predict_proba") else None
    cm = confusion_matrix(y_test, pred, labels=[0, 1, 2])
    plt.figure(figsize=(4.2, 3.6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES, cbar=False)
    plt.xlabel("Predicted"); plt.ylabel("Actual"); plt.title(f"Confusion matrix: {name}")
    plots.append({"file": savefig(f"cm_{name.lower().replace(' ', '_')}"), "title": f"Confusion matrix - {name}", "group": "Models"})
    row = {
        "model": name,
        "accuracy": accuracy_score(y_test, pred),
        "precision_macro": precision_score(y_test, pred, average="macro", zero_division=0),
        "recall_macro": recall_score(y_test, pred, average="macro", zero_division=0),
        "f1_macro": f1_score(y_test, pred, average="macro", zero_division=0),
        "f1_weighted": f1_score(y_test, pred, average="weighted", zero_division=0),
        "prediabetes_recall": recall_score(y_test, pred, labels=[1], average="macro", zero_division=0),
        "roc_auc_ovr": roc_auc_score(y_test, proba, multi_class="ovr") if proba is not None else None,
        "train_rows": int(train_rows),
        "fit_seconds": round(seconds, 2),
    }
    report = classification_report(y_test, pred, target_names=CLASS_NAMES, output_dict=True, zero_division=0)
    return row, cm.tolist(), report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", type=int, default=0, help="subsample N rows of real data (0 = all)")
    ap.add_argument("--synthetic-n", type=int, default=60_000)
    ap.add_argument("--csv", type=str, default="", help="path to diabetes_012 CSV (e.g. on Kaggle /kaggle/input/...)")
    args = ap.parse_args()
    csv_path = Path(args.csv) if args.csv else RAW_CSV
    for d in (PLOTS, MODELS):
        d.mkdir(parents=True, exist_ok=True)
    plots: list[dict] = []
    M: dict = {"disclaimer": "Educational screening project. Not a medical diagnosis."}

    # =====================================================================
    # 2. ML PROJECT LIFECYCLE - step 1: problem framing + data loading
    #    Problem: 3-class classification of survey respondents into Normal / Prediabetes / Diabetes,
    #    plus a regression "risk score" (proxy target, see section 2b).
    # =====================================================================
    if csv_path.exists():
        df = pd.read_csv(csv_path)
        source = "kaggle:alexteboul/diabetes-health-indicators-dataset/diabetes_012_health_indicators_BRFSS2015.csv"
        if args.sample and args.sample < len(df):
            df = df.sample(args.sample, random_state=SEED)
    else:
        print("[!] Real CSV not found -> using SYNTHETIC demo data (same schema). Metrics are NOT real-world.")
        df = make_synthetic(args.synthetic_n, SEED)
        source = "synthetic_demo"
    M["data_source"] = source
    M["synthetic"] = source == "synthetic_demo"
    assert list(df.columns) == [TARGET] + RAW_FEATURES, "Unexpected columns"
    print(f"Loaded {len(df):,} rows from {source}")

    # =====================================================================
    # 1. DATA ANALYSIS, STATISTICS, PROBABILITY & EDA
    # =====================================================================
    M["rows_raw"] = int(len(df))
    M["missing_values"] = {k: int(v) for k, v in df.isna().sum().items()}
    dup = int(df.duplicated().sum())
    M["duplicates_dropped"] = dup
    df = df.drop_duplicates().reset_index(drop=True)   # survey has many identical answer rows
    df[TARGET] = df[TARGET].astype(int)
    M["rows_clean"] = int(len(df))

    # Summary statistics (mean, std, quartiles + skewness/kurtosis for shape of distribution)
    desc = df.describe().T
    desc["skew"] = df.skew()
    desc["kurtosis"] = df.kurtosis()
    desc.round(3).to_csv(ART / "summary_stats.csv")
    M["summary_stats"] = desc.round(3).reset_index().rename(columns={"index": "feature"}).to_dict(orient="records")

    counts = df[TARGET].value_counts().sort_index()
    M["class_counts"] = {CLASS_NAMES[i]: int(c) for i, c in counts.items()}
    M["class_prior"] = {CLASS_NAMES[i]: round(c / len(df), 4) for i, c in counts.items()}

    # Probability intuition: conditional probabilities + Bayes theorem worked example
    p_diab = (df[TARGET] == 2).mean()
    p_bp = (df["HighBP"] == 1).mean()
    p_bp_given_diab = (df.loc[df[TARGET] == 2, "HighBP"] == 1).mean()
    p_diab_given_bp_bayes = p_bp_given_diab * p_diab / p_bp      # Bayes: P(D|BP) = P(BP|D)P(D)/P(BP)
    p_diab_given_bp_direct = (df.loc[df["HighBP"] == 1, TARGET] == 2).mean()
    cond = {}
    for f in ["HighBP", "HighChol", "DiffWalk", "PhysActivity", "Smoker"]:
        cond[f] = {f"{f}=0": {CLASS_NAMES[c]: round(((df[f] == 0) & (df[TARGET] == c)).sum() / (df[f] == 0).sum(), 4) for c in range(3)},
                   f"{f}=1": {CLASS_NAMES[c]: round(((df[f] == 1) & (df[TARGET] == c)).sum() / (df[f] == 1).sum(), 4) for c in range(3)}}
    M["probability"] = {
        "P(Diabetes)": round(p_diab, 4), "P(HighBP)": round(p_bp, 4),
        "P(HighBP|Diabetes)": round(p_bp_given_diab, 4),
        "P(Diabetes|HighBP) via Bayes": round(p_diab_given_bp_bayes, 4),
        "P(Diabetes|HighBP) direct count": round(p_diab_given_bp_direct, 4),
        "conditional_by_feature": cond,
    }

    # Outliers: IQR rule + z-score on continuous columns
    outl = {}
    for col in ["BMI", "MentHlth", "PhysHlth"]:
        q1, q3 = df[col].quantile([0.25, 0.75])
        iqr = q3 - q1
        outl[col] = {"iqr_low": float(q1 - 1.5 * iqr), "iqr_high": float(q3 + 1.5 * iqr),
                     "iqr_outliers": int(((df[col] < q1 - 1.5 * iqr) | (df[col] > q3 + 1.5 * iqr)).sum()),
                     "z_gt_3": int((np.abs(stats.zscore(df[col])) > 3).sum())}
    M["outliers"] = outl
    M["bmi_modelling_clip"] = [12, 60]

    # --- EDA plots ---
    labels = df[TARGET].map(dict(enumerate(CLASS_NAMES)))
    plt.figure(figsize=(5, 3.4))
    ax = sns.countplot(x=labels, order=CLASS_NAMES, palette=PALETTE)
    for p in ax.patches:
        ax.annotate(f"{p.get_height() / len(df):.1%}", (p.get_x() + p.get_width() / 2, p.get_height()), ha="center", va="bottom")
    plt.title("Class distribution (imbalanced)"); plt.xlabel("")
    plots.append({"file": savefig("eda_class_distribution"), "title": "Class distribution", "group": "EDA"})

    plt.figure(figsize=(6, 3.6))
    for c in CLASS_NAMES:
        sns.kdeplot(df.loc[labels == c, "BMI"].clip(12, 60), label=c, color=PALETTE[c], fill=True, alpha=.25, common_norm=False)
    plt.legend(); plt.title("BMI distribution by class")
    plots.append({"file": savefig("eda_bmi_by_class"), "title": "BMI distribution by class", "group": "EDA"})

    plt.figure(figsize=(6, 3.6))
    ct = pd.crosstab(df["Age"], labels, normalize="index")[CLASS_NAMES]
    ct.plot(kind="bar", stacked=True, color=[PALETTE[c] for c in CLASS_NAMES], ax=plt.gca(), width=.85)
    plt.title("P(class | age code)"); plt.ylabel("probability"); plt.xlabel("Age code (1=18-24 ... 13=80+)")
    plots.append({"file": savefig("eda_prob_by_age"), "title": "Probability of class by age", "group": "EDA"})

    plt.figure(figsize=(9, 7.5))
    corr = df.corr()
    sns.heatmap(corr, cmap="RdBu_r", center=0, square=True, cbar_kws={"shrink": .6}, linewidths=.3)
    plt.title("Correlation heatmap (Pearson)")
    plots.append({"file": savefig("eda_corr_heatmap"), "title": "Correlation heatmap", "group": "EDA"})
    M["target_correlation"] = corr[TARGET].drop(TARGET).sort_values(ascending=False).round(4).to_dict()

    fig, axes = plt.subplots(1, 3, figsize=(9, 3.2))
    for ax, col in zip(axes, ["BMI", "MentHlth", "PhysHlth"]):
        sns.boxplot(y=df[col], ax=ax, color="#9DB4C0", fliersize=1.5); ax.set_title(col)
    fig.suptitle("Outliers (boxplots, IQR whiskers)")
    plots.append({"file": savefig("eda_boxplots_outliers"), "title": "Outlier boxplots", "group": "EDA"})

    plt.figure(figsize=(6, 3.4))
    gh = pd.crosstab(df["GenHlth"], labels, normalize="index")[CLASS_NAMES]
    gh.plot(kind="bar", color=[PALETTE[c] for c in CLASS_NAMES], ax=plt.gca())
    plt.title("P(class | general health 1=excellent..5=poor)"); plt.xlabel("GenHlth")
    plots.append({"file": savefig("eda_prob_by_genhlth"), "title": "Probability by general health", "group": "EDA"})

    # =====================================================================
    # 2. LIFECYCLE step 2-3: feature engineering + preprocessing + train/test split
    # =====================================================================
    X_df = engineer(df)                       # adds BMI_cat, CardioRisk, LifestyleScore, HealthBurden
    y = df[TARGET].to_numpy()
    # Data Split: stratified 80/20 keeps the 2% prediabetes share equal in train and test
    X_train_df, X_test_df, y_train, y_test = train_test_split(X_df, y, test_size=0.2, stratify=y, random_state=SEED)
    X_train, X_test = X_train_df.to_numpy(), X_test_df.to_numpy()
    scaler = StandardScaler().fit(X_train)    # fit ONLY on train (no data leakage)
    Xs_train, Xs_test = scaler.transform(X_train), scaler.transform(X_test)
    M["split"] = {"train": int(len(y_train)), "test": int(len(y_test)), "stratified": True, "test_size": 0.2}
    M["features"] = MODEL_FEATURES
    M["imbalance_strategy"] = ["stratified split", "class_weight='balanced' (LR, SVM, DT, RF)",
                               "random undersampling for KNN/SVM training", "model selection by macro-F1, not accuracy",
                               "prediabetes recall reported separately"]

    rows, cms, reports, models = [], {}, {}, {}

    def run(name, model, Xtr, ytr, Xte):
        t = time.time(); model.fit(Xtr, ytr); sec = time.time() - t
        row, cm, rep = clf_metrics(name, model, Xte, y_test, len(ytr), sec, plots)
        rows.append(row); cms[name] = cm; reports[name] = rep; models[name] = model
        print(f"  {name:<22} acc={row['accuracy']:.3f} f1_macro={row['f1_macro']:.3f} pre_recall={row['prediabetes_recall']:.3f} ({sec:.1f}s)")
        return model

    # =====================================================================
    # 2b. LINEAR REGRESSION (continuous risk score)
    #   Disclosure: dataset has NO HbA1c/glucose. Proxy regression target = ordinal Diabetes_012 (0,1,2).
    #   Prediction is mapped to a 0-100 "risk score" = clip(pred / 2 * 100). It is a ranking score, not a lab value.
    #   Data Split : same stratified 80/20 split
    #   Model      : y_hat = w.x + b
    #   Loss       : Mean Squared Error (ordinary least squares)
    #   Optimizer  : closed-form least squares (lstsq / normal equation), no iterations
    # =====================================================================
    print("Regression models (proxy target = Diabetes_012 as 0/1/2):")
    reg_rows, regs = [], {}

    def reg_eval(name, model, Xtr, Xte):
        t = time.time(); model.fit(Xtr, y_train); sec = time.time() - t
        p = model.predict(Xte)
        mse = mean_squared_error(y_test, p)
        r = {"model": name, "MSE": mse, "RMSE": float(np.sqrt(mse)), "MAE": mean_absolute_error(y_test, p),
             "R2": r2_score(y_test, p), "fit_seconds": round(sec, 2)}
        reg_rows.append(r); regs[name] = model
        print(f"  {name:<24} RMSE={r['RMSE']:.3f} MAE={r['MAE']:.3f} R2={r['R2']:.3f}")
        return p

    p_lin = reg_eval("Linear Regression", LinearRegression(), Xs_train, Xs_test)
    plt.figure(figsize=(5.4, 3.6))
    sns.boxplot(x=pd.Series(y_test).map(dict(enumerate(CLASS_NAMES))), y=np.clip(p_lin / 2 * 100, 0, 100),
                order=CLASS_NAMES, palette=PALETTE)
    plt.ylabel("risk score 0-100"); plt.xlabel("actual class"); plt.title("Linear regression risk score vs actual class")
    plots.append({"file": savefig("reg_linear_score_by_class"), "title": "Linear regression risk score", "group": "Models"})
    lin = regs["Linear Regression"]
    M["linear_regression_coefficients"] = dict(sorted(zip(MODEL_FEATURES, np.round(lin.coef_, 4)), key=lambda kv: -abs(kv[1])))

    # =====================================================================
    # 3. LOGISTIC REGRESSION (multinomial, 3 classes)
    #   Data Split : stratified 80/20, standardized features
    #   Model      : softmax(W.x + b) -> P(class)
    #   Loss       : multinomial cross-entropy (log-loss) + L2 penalty (C=1.0)
    #   Optimizer  : lbfgs (quasi-Newton); class_weight='balanced' for imbalance
    # =====================================================================
    print("Classifiers:")
    run("Logistic Regression", LogisticRegression(solver="lbfgs", max_iter=2000, class_weight="balanced", C=1.0),
        Xs_train, y_train, Xs_test)

    # =====================================================================
    # 4. SUPPORT VECTOR MACHINE
    #   Data Split : balanced undersample of train (SVM is O(n^2)); scaling is REQUIRED (margin uses distances)
    #   Model      : maximum-margin hyperplane w.x + b = 0 (linear) or in RBF kernel space
    #   Loss       : hinge loss + ||w||^2 regularization (soft margin, C)
    #   Optimizer  : SMO-style quadratic programming solver (libsvm); one-vs-one for 3 classes
    # =====================================================================
    Xb, yb = balanced_subsample(Xs_train, y_train, per_class=2500)
    svm_kernels = {}
    for kernel in ["linear", "rbf"]:
        m = SVC(kernel=kernel, C=1.0, gamma="scale", probability=True, class_weight="balanced", random_state=SEED)
        t = time.time(); m.fit(Xb, yb); sec = time.time() - t
        pr = m.predict(Xs_test)
        svm_kernels[kernel] = {"f1_macro": f1_score(y_test, pr, average="macro"), "accuracy": accuracy_score(y_test, pr),
                               "n_support_vectors": int(m.n_support_.sum()), "fit_seconds": round(sec, 2)}
    M["svm_kernel_comparison"] = svm_kernels
    best_kernel = max(svm_kernels, key=lambda k: svm_kernels[k]["f1_macro"])
    run(f"SVM ({best_kernel})", SVC(kernel=best_kernel, C=1.0, gamma="scale", probability=True,
                                    class_weight="balanced", random_state=SEED), Xb, yb, Xs_test)

    # =====================================================================
    # 5. K-NEAREST NEIGHBORS
    #   Data Split : balanced undersample of train, validation split for choosing K and metric
    #   Model      : majority vote of K nearest training points (lazy learner, no weights learned)
    #   Loss       : none trained; K/metric chosen by validation macro-F1
    #   Optimizer  : grid search over K and distance metric (euclidean vs manhattan); KD/Ball tree search
    # =====================================================================
    Xk, yk = balanced_subsample(Xs_train, y_train, per_class=4000, seed=7)
    Xk_tr, Xk_val, yk_tr, yk_val = train_test_split(Xk, yk, test_size=0.25, stratify=yk, random_state=SEED)
    k_grid, knn_curve = [3, 5, 9, 15, 25, 41], {}
    for metric in ["euclidean", "manhattan"]:
        knn_curve[metric] = []
        for k in k_grid:
            pr = KNeighborsClassifier(n_neighbors=k, metric=metric).fit(Xk_tr, yk_tr).predict(Xk_val)
            knn_curve[metric].append(round(f1_score(yk_val, pr, average="macro"), 4))
    best_metric, best_k = max(((m, k_grid[i]) for m in knn_curve for i in range(len(k_grid))),
                              key=lambda mk: knn_curve[mk[0]][k_grid.index(mk[1])])
    M["knn_selection"] = {"k_grid": k_grid, "val_f1_macro": knn_curve, "best_k": best_k, "best_metric": best_metric}
    plt.figure(figsize=(5.4, 3.4))
    for m_, c_ in zip(knn_curve, [INK, "#C39A1E"]):
        plt.plot(k_grid, knn_curve[m_], marker="o", label=m_, color=c_)
    plt.axvline(best_k, ls="--", color="grey"); plt.xlabel("K"); plt.ylabel("validation macro-F1")
    plt.title("KNN: choosing K and distance metric"); plt.legend()
    plots.append({"file": savefig("knn_k_selection"), "title": "KNN K selection", "group": "Models"})
    run(f"KNN (k={best_k})", KNeighborsClassifier(n_neighbors=best_k, metric=best_metric), Xk, yk, Xs_test)

    # =====================================================================
    # 6. NAIVE BAYES (Gaussian)
    #   Bayes theorem: P(class|x) = P(x|class) P(class) / P(x); "naive" = features independent given class
    #   Data Split : full stratified train
    #   Model      : per-class Gaussian likelihood for each feature x prior
    #   Loss       : maximum likelihood (closed form: class means, variances, priors)
    #   Optimizer  : none iterative - counting/averaging. priors set uniform to counter imbalance
    # =====================================================================
    run("Naive Bayes", GaussianNB(priors=[1 / 3] * 3), Xs_train, y_train, Xs_test)

    # =====================================================================
    # 7. DECISION TREE - classifier and regressor
    #   Data Split : stratified train; depth chosen on test curve (shown for learning, use CV in practice)
    #   Model      : axis-aligned if/else splits
    #   Loss       : Gini impurity or entropy (classifier); squared error (regressor)
    #   Optimizer  : greedy recursive best split (CART), depth control = pre-pruning
    # =====================================================================
    depth_curve = {"depth": [2, 3, 4, 6, 8, 10, 14, 20], "gini": [], "entropy": [], "train_gini": []}
    for d in depth_curve["depth"]:
        for crit in ["gini", "entropy"]:
            t = DecisionTreeClassifier(max_depth=d, criterion=crit, class_weight="balanced", random_state=SEED).fit(X_train, y_train)
            depth_curve[crit].append(round(f1_score(y_test, t.predict(X_test), average="macro"), 4))
            if crit == "gini":
                depth_curve["train_gini"].append(round(f1_score(y_train, t.predict(X_train), average="macro"), 4))
    M["decision_tree_depth_curve"] = depth_curve
    i_best = int(np.argmax(depth_curve["gini"]))
    crit_best = "gini" if max(depth_curve["gini"]) >= max(depth_curve["entropy"]) else "entropy"
    if crit_best == "entropy":
        i_best = int(np.argmax(depth_curve["entropy"]))
    dt_depth = depth_curve["depth"][i_best]
    plt.figure(figsize=(5.6, 3.4))
    plt.plot(depth_curve["depth"], depth_curve["train_gini"], marker="o", color="#9DB4C0", label="train (gini)")
    plt.plot(depth_curve["depth"], depth_curve["gini"], marker="o", color=INK, label="test (gini)")
    plt.plot(depth_curve["depth"], depth_curve["entropy"], marker="s", color="#C39A1E", label="test (entropy)")
    plt.xlabel("max_depth"); plt.ylabel("macro-F1"); plt.title("Decision tree: depth vs overfitting"); plt.legend()
    plots.append({"file": savefig("dt_depth_curve"), "title": "Decision tree depth curve", "group": "Models"})
    dt = run(f"Decision Tree (d={dt_depth})", DecisionTreeClassifier(max_depth=dt_depth, criterion=crit_best,
                                                                       class_weight="balanced", random_state=SEED),
             X_train, y_train, X_test)
    small = DecisionTreeClassifier(max_depth=3, class_weight="balanced", random_state=SEED).fit(X_train, y_train)
    plt.figure(figsize=(16, 6))
    plot_tree(small, feature_names=MODEL_FEATURES, class_names=CLASS_NAMES, filled=True, rounded=True, fontsize=8, impurity=True)
    plt.title("Decision tree (depth 3 view for readability)")
    plots.append({"file": savefig("dt_tree_depth3"), "title": "Decision tree visual (depth 3)", "group": "Models"})
    reg_eval("Decision Tree Regressor", DecisionTreeRegressor(max_depth=8, min_samples_leaf=50, random_state=SEED), X_train, X_test)

    # =====================================================================
    # 8. RANDOM FOREST (bagging ensemble of trees)
    #   Data Split : stratified train; each tree sees a bootstrap sample -> out-of-bag (OOB) rows = free validation
    #   Model      : majority vote / average of many decorrelated trees (random feature subsets, max_features='sqrt')
    #   Loss       : Gini impurity per tree (classifier), squared error (regressor)
    #   Optimizer  : greedy CART splits per tree + bootstrap aggregation
    # =====================================================================
    rf = run("Random Forest", RandomForestClassifier(n_estimators=200, max_depth=14, min_samples_leaf=5,
                                                     class_weight="balanced_subsample", oob_score=True,
                                                     n_jobs=-1, random_state=SEED), X_train, y_train, X_test)
    M["random_forest_oob_accuracy"] = round(float(rf.oob_score_), 4)
    imp = pd.Series(rf.feature_importances_, index=MODEL_FEATURES).sort_values(ascending=False)
    M["feature_importance"] = [{"feature": k, "importance": round(float(v), 4)} for k, v in imp.items()]
    plt.figure(figsize=(6, 5.4))
    sns.barplot(x=imp.values, y=imp.index, color=INK)
    plt.title("Random forest feature importance (Gini decrease)"); plt.xlabel("importance")
    plots.append({"file": savefig("rf_feature_importance"), "title": "Random forest feature importance", "group": "Models"})
    reg_eval("Random Forest Regressor", RandomForestRegressor(n_estimators=120, max_depth=12, min_samples_leaf=20,
                                                              n_jobs=-1, random_state=SEED), X_train, X_test)

    # ---------- model comparison ----------
    comp = pd.DataFrame(rows).sort_values("f1_macro", ascending=False)
    comp.round(4).to_csv(ART / "model_comparison.csv", index=False)
    reg_df = pd.DataFrame(reg_rows).sort_values("RMSE")
    reg_df.round(4).to_csv(ART / "regression_comparison.csv", index=False)
    best_clf_name = comp.iloc[0]["model"]
    best_reg_name = reg_df.iloc[0]["model"]
    M["model_comparison"] = comp.round(4).replace({np.nan: None}).to_dict(orient="records")
    M["regression_comparison"] = reg_df.round(4).to_dict(orient="records")
    M["confusion_matrices"] = cms
    M["classification_reports"] = reports
    M["best_classifier"] = best_clf_name
    M["best_regressor"] = best_reg_name
    M["selection_metric"] = "f1_macro (accuracy is misleading with 84% Normal)"
    print(f"Best classifier: {best_clf_name} | best regressor: {best_reg_name}")

    plt.figure(figsize=(7, 3.6))
    cm_long = comp.melt(id_vars="model", value_vars=["accuracy", "f1_macro", "prediabetes_recall"])
    sns.barplot(data=cm_long, y="model", x="value", hue="variable", palette=[ "#9DB4C0", INK, "#C39A1E"])
    plt.title("Model comparison"); plt.xlabel(""); plt.ylabel(""); plt.legend(fontsize=8)
    plots.append({"file": savefig("model_comparison"), "title": "Model comparison", "group": "Models"})

    # =====================================================================
    # 9. PCA (unsupervised dimensionality reduction)
    #   Model : orthogonal directions of max variance (eigenvectors of covariance of standardized data)
    #   Objective: maximize retained variance = minimize reconstruction error; solved by SVD
    # =====================================================================
    pca_full = PCA(random_state=SEED).fit(Xs_train)
    evr = pca_full.explained_variance_ratio_
    M["pca"] = {"explained_variance_ratio": np.round(evr, 4).tolist(),
                "cumulative": np.round(np.cumsum(evr), 4).tolist(),
                "components_for_80pct": int(np.searchsorted(np.cumsum(evr), 0.80) + 1),
                "pc1_top_loadings": dict(sorted(zip(MODEL_FEATURES, np.round(pca_full.components_[0], 3)), key=lambda kv: -abs(kv[1]))[:6]),
                "pc2_top_loadings": dict(sorted(zip(MODEL_FEATURES, np.round(pca_full.components_[1], 3)), key=lambda kv: -abs(kv[1]))[:6])}
    pca2 = PCA(n_components=2, random_state=SEED).fit(Xs_train)
    plt.figure(figsize=(6, 3.4))
    plt.bar(range(1, len(evr) + 1), evr, color="#9DB4C0", label="per component")
    plt.plot(range(1, len(evr) + 1), np.cumsum(evr), marker="o", color=INK, label="cumulative")
    plt.axhline(.8, ls="--", color="grey"); plt.xlabel("principal component"); plt.ylabel("explained variance ratio")
    plt.title("PCA explained variance"); plt.legend()
    plots.append({"file": savefig("pca_explained_variance"), "title": "PCA explained variance", "group": "Unsupervised"})
    rng = np.random.default_rng(SEED)
    vis_idx = rng.choice(len(Xs_test), size=min(4000, len(Xs_test)), replace=False)
    Z = pca2.transform(Xs_test[vis_idx])
    plt.figure(figsize=(6, 4.4))
    for c in [0, 2, 1]:
        mk = y_test[vis_idx] == c
        plt.scatter(Z[mk, 0], Z[mk, 1], s=6, alpha=.45, color=PALETTE[CLASS_NAMES[c]], label=CLASS_NAMES[c])
    plt.xlabel("PC1"); plt.ylabel("PC2"); plt.title("PCA 2D projection (test set)"); plt.legend(markerscale=3)
    plots.append({"file": savefig("pca_scatter_2d"), "title": "PCA 2D scatter", "group": "Unsupervised"})

    # =====================================================================
    # 10. K-MEANS + HIERARCHICAL CLUSTERING
    #   K-Means objective: minimize within-cluster sum of squared Euclidean distances (inertia)
    #   Optimizer: Lloyd's algorithm (assign -> update centroids), k-means++ init. K chosen by elbow + silhouette.
    #   Hierarchical: agglomerative, Ward linkage (merge pair that least increases variance), Euclidean distance.
    # =====================================================================
    clus_idx = rng.choice(len(Xs_train), size=min(20000, len(Xs_train)), replace=False)
    Xc = Xs_train[clus_idx]
    sil_idx = rng.choice(len(Xc), size=min(5000, len(Xc)), replace=False)
    ks, inertia, sil = list(range(2, 9)), [], []
    for k in ks:
        km = KMeans(n_clusters=k, n_init=10, random_state=SEED).fit(Xc)
        inertia.append(float(km.inertia_)); sil.append(float(silhouette_score(Xc[sil_idx], km.labels_[sil_idx])))
    best_k_km = ks[int(np.argmax(sil))]
    if best_k_km == 2:   # 2 clusters is rarely useful for profiling; prefer best among k>=3
        best_k_km = ks[1 + int(np.argmax(sil[1:]))]
    M["kmeans_selection"] = {"k": ks, "inertia": np.round(inertia, 1).tolist(), "silhouette": np.round(sil, 4).tolist(), "chosen_k": best_k_km}
    fig, ax1 = plt.subplots(figsize=(6, 3.4))
    ax1.plot(ks, inertia, marker="o", color=INK); ax1.set_xlabel("k"); ax1.set_ylabel("inertia (elbow)")
    ax2 = ax1.twinx(); ax2.plot(ks, sil, marker="s", color="#C39A1E"); ax2.set_ylabel("silhouette", color="#C39A1E")
    ax1.axvline(best_k_km, ls="--", color="grey"); plt.title("K-Means: elbow + silhouette")
    plots.append({"file": savefig("kmeans_elbow_silhouette"), "title": "K-Means elbow + silhouette", "group": "Unsupervised"})
    kmeans = KMeans(n_clusters=best_k_km, n_init=10, random_state=SEED).fit(Xc)

    # cluster profiling on the full train set
    tr_clusters = kmeans.predict(Xs_train)
    prof = X_train_df.assign(cluster=tr_clusters, y=y_train)
    profiles = []
    for c in range(best_k_km):
        g = prof[prof.cluster == c]
        rates = {CLASS_NAMES[i]: round(float((g.y == i).mean()), 4) for i in range(3)}
        # label = the 3 traits where this cluster differs most from the overall average (in std units)
        words = {"Age": ("older", "younger"), "BMI": ("higher BMI", "lower BMI"), "HighBP": ("more high BP", "less high BP"),
                 "HighChol": ("more high cholesterol", "less high cholesterol"), "GenHlth": ("poorer general health", "better general health"),
                 "PhysActivity": ("more active", "less active"), "DiffWalk": ("more walking difficulty", "less walking difficulty"),
                 "Income": ("higher income", "lower income")}
        dev = {f: (g[f].mean() - prof[f].mean()) / (prof[f].std() + 1e-9) for f in words}
        desc_bits = [words[f][0 if d > 0 else 1] for f, d in sorted(dev.items(), key=lambda kv: -abs(kv[1]))[:3] if abs(d) > 0.15]
        profiles.append({"cluster": c, "size": int(len(g)), "share": round(len(g) / len(prof), 4), "class_rates": rates,
                         "label": ", ".join(desc_bits) or "mixed / average profile",
                         "means": {f: round(float(g[f].mean()), 3) for f in ["Age", "BMI", "HighBP", "HighChol", "GenHlth",
                                                                              "PhysActivity", "DiffWalk", "Income", "CardioRisk"]}})
    M["cluster_profiles"] = profiles
    pm = pd.DataFrame([{**p["means"], "Diabetes rate": p["class_rates"]["Diabetes"], "Prediabetes rate": p["class_rates"]["Prediabetes"]}
                       for p in profiles], index=[f"C{p['cluster']}" for p in profiles])
    plt.figure(figsize=(8, 0.6 * best_k_km + 1.6))
    sns.heatmap((pm - pm.mean()) / (pm.std() + 1e-9), annot=pm.round(2), fmt="", cmap="RdBu_r", center=0, cbar=False)
    plt.title("Cluster profiles (color = relative to other clusters)")
    plots.append({"file": savefig("kmeans_cluster_profiles"), "title": "K-Means cluster profiles", "group": "Unsupervised"})

    h_idx = rng.choice(len(Xs_train), size=min(1500, len(Xs_train)), replace=False)
    Lk = linkage(Xs_train[h_idx], method="ward", metric="euclidean")
    plt.figure(figsize=(9, 3.8))
    dendrogram(Lk, truncate_mode="lastp", p=30, color_threshold=None, above_threshold_color=INK)
    plt.title("Hierarchical clustering dendrogram (Ward, Euclidean, 1,500-row sample)"); plt.xlabel("merged groups")
    plots.append({"file": savefig("hier_dendrogram"), "title": "Hierarchical dendrogram", "group": "Unsupervised"})
    h_labels = fcluster(Lk, t=best_k_km, criterion="maxclust")
    agg = AgglomerativeClustering(n_clusters=best_k_km, linkage="average", metric="manhattan").fit(Xs_train[h_idx])
    M["hierarchical"] = {"sample": int(len(h_idx)), "ward_silhouette": round(float(silhouette_score(Xs_train[h_idx], h_labels)), 4),
                         "average_manhattan_silhouette": round(float(silhouette_score(Xs_train[h_idx], agg.labels_, metric="manhattan")), 4)}

    # =====================================================================
    # 11. ANOMALY DETECTION - unusual patient records
    #   Isolation Forest: anomalies are isolated with fewer random splits (short path length). contamination=1%
    #   LOF: local density compared with neighbours. Z-score/IQR: univariate rules (section 1).
    # =====================================================================
    iso = IsolationForest(n_estimators=200, contamination=0.01, random_state=SEED, n_jobs=-1).fit(Xs_train)
    iso_flags = iso.predict(Xs_test) == -1
    lof_idx = rng.choice(len(Xs_test), size=min(8000, len(Xs_test)), replace=False)
    lof_flags = LocalOutlierFactor(n_neighbors=35, contamination=0.01).fit_predict(Xs_test[lof_idx]) == -1
    z_flags = (np.abs((X_test_df[["BMI", "MentHlth", "PhysHlth"]] - X_train_df[["BMI", "MentHlth", "PhysHlth"]].mean())
                      / X_train_df[["BMI", "MentHlth", "PhysHlth"]].std()) > 3).any(axis=1).to_numpy()
    anom = X_test_df[iso_flags]
    M["anomaly"] = {"isolation_forest_flagged": int(iso_flags.sum()), "isolation_forest_rate": round(float(iso_flags.mean()), 4),
                    "lof_flagged_in_sample": int(lof_flags.sum()), "lof_sample": int(len(lof_idx)),
                    "zscore_flagged": int(z_flags.sum()), "iso_and_z_overlap": int((iso_flags & z_flags).sum()),
                    "anomaly_vs_normal_means": {f: [round(float(anom[f].mean()), 2), round(float(X_test_df[~iso_flags][f].mean()), 2)]
                                                for f in ["BMI", "Age", "GenHlth", "PhysHlth", "MentHlth", "CardioRisk"]},
                    "diabetes_rate_in_anomalies": round(float((y_test[iso_flags] == 2).mean()), 4) if iso_flags.any() else None}
    Za = pca2.transform(Xs_test[vis_idx])
    fl = iso_flags[vis_idx]
    plt.figure(figsize=(6, 4.2))
    plt.scatter(Za[~fl, 0], Za[~fl, 1], s=5, alpha=.3, color="#9DB4C0", label="normal record")
    plt.scatter(Za[fl, 0], Za[fl, 1], s=22, color="#B23A48", marker="x", label="Isolation Forest anomaly")
    plt.xlabel("PC1"); plt.ylabel("PC2"); plt.title("Anomalies on the PCA map"); plt.legend()
    plots.append({"file": savefig("anomaly_pca"), "title": "Anomaly detection on PCA map", "group": "Unsupervised"})

    # =====================================================================
    # SAVE ARTIFACTS
    # =====================================================================
    best_clf = models[best_clf_name]
    needs_scaled = not best_clf_name.startswith(("Decision Tree", "Random Forest"))
    clf_pipe = Pipeline([("scaler", scaler), ("model", best_clf)]) if needs_scaled else Pipeline([("model", best_clf)])
    best_reg = regs[best_reg_name]
    reg_pipe = Pipeline([("scaler", scaler), ("model", best_reg)]) if best_reg_name == "Linear Regression" else Pipeline([("model", best_reg)])
    joblib.dump(clf_pipe, MODELS / "best_classifier.joblib", compress=3)
    joblib.dump(reg_pipe, MODELS / "best_regressor.joblib", compress=3)
    joblib.dump(scaler, MODELS / "scaler.joblib")
    joblib.dump(pca2, MODELS / "pca2.joblib")
    joblib.dump(kmeans, MODELS / "kmeans.joblib")
    joblib.dump(iso, MODELS / "isolation_forest.joblib", compress=3)
    meta = {"features": MODEL_FEATURES, "class_names": CLASS_NAMES, "best_classifier": best_clf_name,
            "best_regressor": best_reg_name, "cluster_profiles": profiles, "data_source": source}
    (MODELS / "meta.json").write_text(json.dumps(meta, indent=2))

    # Browser (offline) model: logistic regression + linear regression + PCA + KMeans as plain numbers
    lr = models["Logistic Regression"]
    browser = {
        "note": "Offline in-browser model = Logistic Regression (not necessarily the best model). Anomaly = z-score rule.",
        "features": MODEL_FEATURES, "class_names": CLASS_NAMES,
        "scaler_mean": scaler.mean_.round(6).tolist(), "scaler_scale": scaler.scale_.round(6).tolist(),
        "logreg_coef": lr.coef_.round(6).tolist(), "logreg_intercept": lr.intercept_.round(6).tolist(),
        "linreg_coef": lin.coef_.round(6).tolist(), "linreg_intercept": float(round(lin.intercept_, 6)),
        "pca_components": pca2.components_.round(6).tolist(), "pca_mean": pca2.mean_.round(6).tolist(),
        "kmeans_centers": kmeans.cluster_centers_.round(6).tolist(),
        "z_rule": {"features": ["BMI", "MentHlth", "PhysHlth"],
                   "mean": X_train_df[["BMI", "MentHlth", "PhysHlth"]].mean().round(4).tolist(),
                   "std": X_train_df[["BMI", "MentHlth", "PhysHlth"]].std().round(4).tolist(), "threshold": 3.0},
        "pca_points": [{"x": round(float(a), 3), "y": round(float(b), 3), "c": int(c)}
                       for (a, b), c in zip(Z[:1200], y_test[vis_idx][:1200])],
    }
    (ART / "browser_model.json").write_text(json.dumps(browser))

    # sample predictions (2 per class from test + 2 anomalies) produced by the SAVED artifacts
    pick = []
    for c in [0, 1, 2]:
        pick += list(rng.choice(np.where(y_test == c)[0], 2, replace=False))
    if iso_flags.any():
        pick += list(np.where(iso_flags)[0][:2])
    samples = []
    raw_test = df.loc[X_test_df.index, RAW_FEATURES]
    for i in pick:
        x_raw = raw_test.iloc[[i]]
        xe = engineer(x_raw).to_numpy()
        proba = clf_pipe.predict_proba(xe)[0]
        xs = scaler.transform(xe)
        reg_pred = float(reg_pipe.predict(xe)[0])
        pc = pca2.transform(xs)[0]
        cl = int(kmeans.predict(xs)[0])
        samples.append({"input": {k: float(v) for k, v in x_raw.iloc[0].items()}, "actual": CLASS_NAMES[int(y_test[i])],
                        "predicted": CLASS_NAMES[int(np.argmax(proba))],
                        "probabilities": {CLASS_NAMES[j]: round(float(p), 4) for j, p in enumerate(proba)},
                        "risk_score": round(float(np.clip(reg_pred / 2 * 100, 0, 100)), 1),
                        "anomaly": bool(iso.predict(xs)[0] == -1), "anomaly_score": round(float(-iso.score_samples(xs)[0]), 4),
                        "pca": [round(float(pc[0]), 3), round(float(pc[1]), 3)], "cluster": cl,
                        "cluster_label": profiles[cl]["label"], "model": best_clf_name})
    (ART / "sample_predictions.json").write_text(json.dumps({"data_source": source, "samples": samples}, indent=2))

    M["plots"] = plots
    M["generated_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    (ART / "metrics.json").write_text(json.dumps(M, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o)))

    # copy for the React app
    web = ROOT / "web/public"
    if web.exists():
        (web / "data").mkdir(exist_ok=True); (web / "plots").mkdir(exist_ok=True)
        for f in ["metrics.json", "sample_predictions.json", "browser_model.json"]:
            shutil.copy(ART / f, web / "data" / f)
        for p in PLOTS.glob("*.png"):
            shutil.copy(p, web / "plots" / p.name)
    print("Done. Artifacts in", ART)


if __name__ == "__main__":
    main()
