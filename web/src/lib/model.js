// Offline inference in the browser.
// Mirrors ml/features.py exactly, then runs the exported Logistic Regression,
// Linear Regression, PCA and K-Means numbers from browser_model.json.
// Used when the FastAPI server is not running.

export const CLASS_NAMES = ["Normal", "Prediabetes", "Diabetes"];
const AGE_LOWER = [18, 25, 30, 35, 40, 45, 50, 55, 60, 65, 70, 75, 80];

export function ageYearsToCode(age) {
  let code = 1;
  AGE_LOWER.forEach((lower, i) => { if (age >= lower) code = i + 1; });
  return code;
}

export function ageCodeToLabel(code) {
  const lo = AGE_LOWER[code - 1];
  return code === 13 ? "80+" : `${lo}–${AGE_LOWER[code] - 1}`;
}

// Same as ml/features.py -> engineer()
export function engineer(p) {
  const bmi = Math.min(60, Math.max(12, p.BMI));
  const bmiCat = bmi < 25 ? 0 : bmi < 30 ? 1 : bmi < 40 ? 2 : 3;
  return {
    ...p,
    BMI: bmi,
    BMI_cat: bmiCat,
    CardioRisk: p.HighBP + p.HighChol + p.HeartDiseaseorAttack + p.Stroke,
    LifestyleScore: p.PhysActivity + p.Fruits + p.Veggies - p.Smoker - p.HvyAlcoholConsump,
    HealthBurden: (p.PhysHlth + p.MentHlth) / 60,
  };
}

const dot = (a, b) => a.reduce((s, v, i) => s + v * b[i], 0);

export function predictOffline(patient, bm, clusterProfiles) {
  const e = engineer(patient);
  const x = bm.features.map((f) => e[f]);
  const xs = x.map((v, i) => (v - bm.scaler_mean[i]) / bm.scaler_scale[i]);

  // softmax(W·x + b)
  const logits = bm.logreg_coef.map((w, k) => dot(w, xs) + bm.logreg_intercept[k]);
  const m = Math.max(...logits);
  const ex = logits.map((l) => Math.exp(l - m));
  const sum = ex.reduce((a, b) => a + b, 0);
  const proba = ex.map((v) => v / sum);
  const best = proba.indexOf(Math.max(...proba));

  const reg = dot(bm.linreg_coef, xs) + bm.linreg_intercept;
  const pc = bm.pca_components.map((comp) => dot(comp, xs.map((v, i) => v - bm.pca_mean[i])));

  let cluster = 0, bestD = Infinity;
  bm.kmeans_centers.forEach((c, k) => {
    const d = c.reduce((s, v, i) => s + (v - xs[i]) ** 2, 0);
    if (d < bestD) { bestD = d; cluster = k; }
  });

  const z = bm.z_rule;
  const zs = z.features.map((f, i) => Math.abs((e[f] - z.mean[i]) / z.std[i]));
  const anomaly = zs.some((v) => v > z.threshold);
  const profile = clusterProfiles?.[cluster];

  return {
    predicted: CLASS_NAMES[best],
    probabilities: Object.fromEntries(CLASS_NAMES.map((c, i) => [c, proba[i]])),
    risk_score: Math.round(Math.min(100, Math.max(0, (reg / 2) * 100)) * 10) / 10,
    anomaly,
    anomaly_score: Math.max(...zs),
    pca: pc,
    cluster,
    cluster_label: profile?.label ?? "",
    cluster_class_rates: profile?.class_rates,
    model: "Logistic Regression (in-browser)",
    source: "offline",
  };
}
