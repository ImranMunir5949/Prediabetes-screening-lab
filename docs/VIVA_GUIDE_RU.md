# Model Comparison & Viva Guide (Roman Urdu)

> **Disclaimer:** Yeh educational/screening ML project hai, clinical diagnosis nahi. Prediabetes ka diagnosis
> lab test (HbA1c 5.7–6.4%, fasting glucose 100–125 mg/dL, ya OGTT) aur doctor se hota hai.

> **Numbers ka note:** Neeche wale numbers **synthetic demo data** (same schema, 60,000 rows) ke run se hain.
> Real Kaggle CSV `data/raw/` mein rakh kar `python train_prediabetes.py` chalao, phir `artifacts/model_comparison.csv`
> se apne real numbers yahan update karo. Real BRFSS data pe bhi pattern milta julta hota hai: macro-F1 kareeb 0.4–0.5,
> aur prediabetes sab se mushkil class hai.

## 1. Dataset ek nazar mein

| Cheez | Value |
|---|---|
| Kaggle slug | `alexteboul/diabetes-health-indicators-dataset` |
| File | `diabetes_012_health_indicators_BRFSS2015.csv` (253,680 rows, 21 features) |
| Target | `Diabetes_012`: 0 = no diabetes (ya sirf pregnancy mein), 1 = prediabetes, 2 = diabetes |
| Imbalance | Real file: ~84.2% Normal, ~1.8% Prediabetes, ~13.9% Diabetes |
| Lab values | **Nahi hain.** Glucose / HbA1c column nahi. Yeh telephone survey (CDC BRFSS 2015) hai |
| Engineered features | `BMI_cat`, `CardioRisk`, `LifestyleScore`, `HealthBurden` |

## 2. Konsa model best raha (synthetic run)

| Model | Accuracy | Macro F1 | Prediabetes recall | ROC-AUC |
|---|---|---|---|---|
| **Random Forest** | 0.765 | **0.450** | 0.014 | 0.714 |
| Logistic Regression | 0.628 | 0.435 | 0.244 | 0.729 |
| SVM (linear) | 0.642 | 0.434 | 0.190 | 0.731 |
| Decision Tree (d=3) | 0.676 | 0.430 | 0.138 | 0.696 |
| KNN (k=5) | 0.690 | 0.419 | 0.063 | 0.656 |
| Naive Bayes | 0.599 | 0.416 | 0.262 | 0.702 |

Regression (risk score): Random Forest Regressor sab se kam RMSE (0.624) aur sab se zyada R² (0.216) ke saath best raha.

**Kya kehna hai viva mein:**
- **Selection metric macro-F1 hai, accuracy nahi.** Agar model har banday ko "Normal" bol de to accuracy ~83% aa jati hai, magar woh model bekaar hai.
- **Random Forest** macro-F1 aur accuracy mein top par hai. Lekin yeh prediabetes ko taqreeban kabhi predict nahi karta (recall 1.4%).
- **Screening ke liye** Logistic Regression ya Naive Bayes zyada behtar hain, kyun ke yeh prediabetes ke ~25% cases pakadte hain. Screening mein false negative (bimar ko "theek" kehna) zyada mehnga parta hai.
- Is liye app mein **API best macro-F1 model (RF)** serve karti hai. **Offline mode Logistic Regression** use karta hai, jo explainable aur fast hai.
- Prediabetes mushkil kyun hai: yeh Normal aur Diabetes ke beech ki halat hai, survey answers mein iska signal kamzor hai, aur sirf ~2% rows hain.

## 3. Class imbalance kaise handle ki

1. **Stratified train/test split:** test set mein bhi prediabetes ka 2% share wahi rehta hai.
2. **`class_weight="balanced"`** (LR, SVM, Decision Tree) aur `balanced_subsample` (Random Forest): har class ka loss uski frequency ke ulta weight hota hai, yani rare class ki galti zyada mehngi.
3. **Random undersampling:** KNN aur SVM ko balanced subset pe train kiya (har class se max 2,500 ya 4,000 rows). Yeh imbalance bhi theek karta hai aur speed bhi deta hai, kyun ke SVM O(n²) hai.
4. **Naive Bayes mein uniform priors** (1/3 each), taake 84% wala prior har prediction ko "Normal" ki taraf na kheenche.
5. **Metric:** macro-F1 se selection, aur prediabetes recall alag report.
6. **Aage kya ho sakta tha:** SMOTE (`imblearn`), decision threshold tuning, ya cost-sensitive learning.

## 4. Har model ke 4 core elements (script ke comments mein bhi hain)

| Model | Data split | Model (hypothesis) | Loss / Objective | Optimizer / Split rule |
|---|---|---|---|---|
| Linear Regression | stratified 80/20, scaled | y = w·x + b | MSE | closed-form least squares |
| Logistic Regression | 80/20, scaled | softmax(Wx + b) | cross-entropy + L2 | lbfgs |
| SVM | balanced subsample, scaled | max-margin hyperplane (linear / RBF kernel) | hinge loss + ‖w‖² | SMO (libsvm), one-vs-one |
| KNN | balanced subsample + validation | K nearest neighbours ka vote | koi training loss nahi | K aur distance ka grid search |
| Naive Bayes | 80/20 | P(x\|c)·P(c), features independent | max likelihood | closed form (mean/variance count) |
| Decision Tree | 80/20 | if/else splits | Gini / entropy (clf), squared error (reg) | greedy CART + max_depth |
| Random Forest | bootstrap per tree, OOB | trees ka vote / average | Gini per tree | CART + bagging + random features |
| PCA | train, scaled | orthogonal directions | max variance (= min reconstruction error) | SVD |
| K-Means | 20k sample, scaled | k centroids | inertia (within-cluster SSE) | Lloyd's + k-means++ |
| Hierarchical | 1,500 sample | merge tree | Ward: variance increase kam se kam | agglomerative |
| Isolation Forest | train, scaled | random isolation trees | path length (short = anomaly) | random splits, contamination 1% |

## 5. Unsupervised results (synthetic run)

- **PCA:** 80% variance rakhne ke liye 15 components (25 mein se) chahiye. Matlab features zyada correlated nahi; 2D plot sirf visualization ke liye hai.
- **K-Means:** k = 3 (silhouette ke hisab se, k = 2 chhor kar). Ek cluster "older, high BP, high cholesterol" hai jisme ~31% diabetes hai, jab ke healthy cluster mein ~5%.
- **Silhouette kam (~0.1) hai:** survey data mein clear, alag alag groups nahi hote. Yeh imaandari se viva mein bolo.
- **Anomaly:** Isolation Forest ne ~1.1% records flag kiye. Un mein diabetes rate ~45% hai (normal ~14%). Yeh zyada bimar ya data-entry jaise unusual records hain, jaise BMI 90.

## 6. Viva ke 5 sharp sawal-jawab

**Q1. Accuracy 76% hai, phir bhi aap Random Forest ko perfect kyun nahi kehte?**
Data imbalanced hai: 83% Normal. Sirf "Normal" bolne wala model bhi ~83% accuracy le leta hai. Is liye maine macro-F1, per-class recall aur confusion matrix dekha. RF ka prediabetes recall sirf 1.4% hai. Screening ke liye Logistic Regression behtar trade-off deta hai.

**Q2. Aap ke paas HbA1c nahi hai, to regression kis cheez ki kar rahe ho?**
Proxy target: `Diabetes_012` ko 0, 1, 2 number maan kar regression kiya, aur output ko 0–100 risk score mein scale kiya. Yeh HbA1c value nahi, sirf ranking score hai. Maine yeh UI aur API dono mein clearly disclose kiya hai. R² kam (~0.2) hai kyun ke target discrete hai aur survey features kamzor signal dete hain.

**Q3. SVM aur KNN ke liye scaling kyun zaroori hai, aur Random Forest ke liye kyun nahi?**
SVM ka margin aur KNN ki distance dono Euclidean distance pe chalte hain. BMI (12–98) aur HighBP (0/1) ka scale alag hai. Scaling ke baghair bara scale wala feature distance pe haavi ho jata hai. Trees sirf threshold compare karte hain (BMI > 30?), is liye un pe scaling ka asar nahi hota. Scaler sirf train data pe fit kiya, taake leakage na ho.

**Q4. Naive Bayes "naive" kyun hai, aur yahan us ki assumption kahan tootti hai?**
Woh maanta hai ke class diye jaane par har feature independent hai: P(x|c) = Π P(xᵢ|c). Yahan HighBP, HighChol aur `CardioRisk` aapas mein correlated hain (CardioRisk to unhi ka sum hai). Is se probabilities over-confident ho jati hain. Phir bhi ranking theek rehti hai, aur prediabetes recall sab se zyada (~26%) aaya.

**Q5. Decision tree ki depth kaise choose ki, aur Random Forest overfitting kaise kam karta hai?**
Depth curve banaya (2 se 20). Train F1 depth 20 pe 0.75 tak gaya, magar test F1 depth 3 pe peak (0.43) kar ke gir gaya. Yeh classic overfitting hai, is liye max_depth chhota rakha. Random Forest har tree ko bootstrap sample aur random feature subset deta hai, phir vote karta hai. Is se variance kam hota hai. Out-of-bag rows (har tree ke ~37% unseen rows) free validation dete hain.

**Bonus: Bayes theorem ka example?**
P(Diabetes | HighBP) = P(HighBP | Diabetes) × P(Diabetes) / P(HighBP). Script yeh value Bayes se bhi nikalti hai aur seedha count se bhi. Dono same aati hain (`metrics.json` → `probability`).

## 7. Limitations (imaandari wala section)

- Survey self-reported hai, lab values nahi. Yeh diagnosis tool nahi.
- Cross-sectional data hai, is liye causation claim nahi kar sakte.
- Prediabetes label "ever told by a doctor" hai. Bohat se log apni prediabetes se waqif hi nahi, to label noisy hai.
- Synthetic run ke numbers real-world results nahi.
