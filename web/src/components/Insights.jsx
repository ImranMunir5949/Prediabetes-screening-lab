import { useState } from "react";
import { CLASS_NAMES } from "../lib/model.js";
import GitGuide from "./GitGuide.jsx";

const f3 = (v) => (v === null || v === undefined ? "–" : Number(v).toFixed(3));
const pct = (v) => `${(v * 100).toFixed(1)}%`;

function Comparison({ m }) {
  const cols = [["accuracy", "Accuracy"], ["precision_macro", "Precision"], ["recall_macro", "Recall"],
    ["f1_macro", "Macro F1"], ["prediabetes_recall", "Prediabetes recall"], ["roc_auc_ovr", "ROC-AUC"]];
  const maxOf = (k) => Math.max(...m.model_comparison.map((r) => r[k] ?? 0));
  return (
    <>
      <p className="lede">
        Ranked by macro F1, because 83% of people are Normal: a model that always says Normal gets high accuracy
        and is useless. The best classifier is <b>{m.best_classifier}</b>. Bold marks the best value in each column.
      </p>
      <div className="table-scroll">
        <table>
          <thead><tr><th>Model</th>{cols.map(([, l]) => <th key={l}>{l}</th>)}<th>Train rows</th><th>Fit (s)</th></tr></thead>
          <tbody>
            {m.model_comparison.map((r) => (
              <tr key={r.model} className={r.model === m.best_classifier ? "best-row" : ""}>
                <td>{r.model}</td>
                {cols.map(([k]) => <td key={k} className={r[k] === maxOf(k) ? "max" : ""}>{f3(r[k])}</td>)}
                <td>{r.train_rows.toLocaleString()}</td><td>{r.fit_seconds}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <h3>Regression (risk score)</h3>
      <p className="lede">
        No HbA1c in this survey, so the regression target is the 0/1/2 label used as a number. Best: <b>{m.best_regressor}</b>.
      </p>
      <div className="table-scroll">
        <table>
          <thead><tr><th>Model</th><th>MSE</th><th>RMSE</th><th>MAE</th><th>R²</th></tr></thead>
          <tbody>{m.regression_comparison.map((r) => (
            <tr key={r.model}><td>{r.model}</td><td>{f3(r.MSE)}</td><td>{f3(r.RMSE)}</td><td>{f3(r.MAE)}</td><td>{f3(r.R2)}</td></tr>
          ))}</tbody>
        </table>
      </div>
      <div className="two">
        <div>
          <h3>SVM kernels</h3>
          <table><thead><tr><th>Kernel</th><th>Macro F1</th><th>Support vectors</th></tr></thead>
            <tbody>{Object.entries(m.svm_kernel_comparison).map(([k, v]) => (
              <tr key={k}><td>{k}</td><td>{f3(v.f1_macro)}</td><td>{v.n_support_vectors}</td></tr>))}</tbody></table>
        </div>
        <div>
          <h3>KNN choice</h3>
          <p>K = {m.knn_selection.best_k}, {m.knn_selection.best_metric} distance, picked on a validation split.</p>
          <h3>Random forest</h3>
          <p>Out-of-bag accuracy {f3(m.random_forest_oob_accuracy)}. Every tree skips about 37% of rows, which act as free validation data.</p>
        </div>
      </div>
    </>
  );
}

function Confusion({ m }) {
  const names = Object.keys(m.confusion_matrices);
  const [sel, setSel] = useState(m.best_classifier);
  const cm = m.confusion_matrices[sel];
  const rep = m.classification_reports[sel];
  const max = Math.max(...cm.flat());
  return (
    <>
      <div className="chips" role="tablist" aria-label="Choose model">
        {names.map((n) => <button key={n} role="tab" aria-selected={n === sel} className={n === sel ? "chip on" : "chip"} onClick={() => setSel(n)}>{n}</button>)}
      </div>
      <div className="two">
        <div>
          <table className="cm">
            <thead><tr><th>Actual ↓ / Predicted →</th>{CLASS_NAMES.map((c) => <th key={c}>{c}</th>)}</tr></thead>
            <tbody>{cm.map((row, i) => (
              <tr key={i}><th>{CLASS_NAMES[i]}</th>{row.map((v, j) => (
                <td key={j} className={i === j ? "diag" : ""} style={{ "--a": v / max }}>{v.toLocaleString()}</td>))}</tr>))}
            </tbody>
          </table>
          <p className="muted small">Diagonal cells are correct. Read the Prediabetes row: how many real prediabetes cases were caught?</p>
        </div>
        <div>
          <table>
            <thead><tr><th>Class</th><th>Precision</th><th>Recall</th><th>F1</th><th>Support</th></tr></thead>
            <tbody>{CLASS_NAMES.map((c) => (
              <tr key={c}><td>{c}</td><td>{f3(rep[c].precision)}</td><td>{f3(rep[c].recall)}</td><td>{f3(rep[c]["f1-score"])}</td><td>{rep[c].support}</td></tr>))}
            </tbody>
          </table>
        </div>
      </div>
    </>
  );
}

function Importance({ m }) {
  const max = m.feature_importance[0].importance;
  const corr = Object.entries(m.target_correlation);
  return (
    <div className="two">
      <div>
        <h3>Random forest importance</h3>
        <ul className="bars">{m.feature_importance.map((f) => (
          <li key={f.feature}><span>{f.feature}</span><div className="bar"><div style={{ width: `${(f.importance / max) * 100}%` }} /></div><em>{f.importance.toFixed(3)}</em></li>))}
        </ul>
      </div>
      <div>
        <h3>Correlation with Diabetes_012</h3>
        <ul className="bars diverging">{corr.map(([k, v]) => (
          <li key={k}><span>{k}</span><div className="bar">
            <div className={v < 0 ? "neg" : "pos"} style={{ width: `${Math.abs(v) * 160}%` }} /></div><em>{v.toFixed(3)}</em></li>))}
        </ul>
        <p className="muted small">Pearson correlation. Negative bars: higher value goes with lower class (e.g. income, activity).</p>
      </div>
    </div>
  );
}

function DataStats({ m }) {
  const p = m.probability;
  return (
    <>
      <div className="two">
        <div>
          <h3>Classes</h3>
          <table><thead><tr><th>Class</th><th>Rows</th><th>Prior P(class)</th></tr></thead>
            <tbody>{CLASS_NAMES.map((c) => <tr key={c}><td>{c}</td><td>{m.class_counts[c].toLocaleString()}</td><td>{pct(m.class_prior[c])}</td></tr>)}</tbody>
          </table>
          <p className="muted small">{m.rows_raw.toLocaleString()} raw rows, {m.duplicates_dropped.toLocaleString()} exact duplicates dropped,
            {" "}{Object.values(m.missing_values).reduce((a, b) => a + b, 0)} missing values.</p>
        </div>
        <div>
          <h3>Bayes theorem, worked</h3>
          <p className="formula">P(D | BP) = P(BP | D) · P(D) / P(BP)</p>
          <p className="formula">= {p["P(HighBP|Diabetes)"]} × {p["P(Diabetes)"]} / {p["P(HighBP)"]} = <b>{p["P(Diabetes|HighBP) via Bayes"]}</b></p>
          <p className="muted small">Counting directly gives {p["P(Diabetes|HighBP) direct count"]}: same answer, which is the point.</p>
        </div>
      </div>
      <h3>Outliers</h3>
      <table><thead><tr><th>Feature</th><th>IQR fence</th><th>IQR outliers</th><th>|z| &gt; 3</th></tr></thead>
        <tbody>{Object.entries(m.outliers).map(([k, v]) => (
          <tr key={k}><td>{k}</td><td>{v.iqr_low.toFixed(1)} to {v.iqr_high.toFixed(1)}</td><td>{v.iqr_outliers.toLocaleString()}</td><td>{v.z_gt_3.toLocaleString()}</td></tr>))}</tbody>
      </table>
      <h3>Anomaly detection</h3>
      <p>Isolation Forest flagged {m.anomaly.isolation_forest_flagged} test records ({pct(m.anomaly.isolation_forest_rate)});
        LOF flagged {m.anomaly.lof_flagged_in_sample} of a {m.anomaly.lof_sample.toLocaleString()}-row sample;
        the z-score rule flagged {m.anomaly.zscore_flagged}. Diabetes rate among Isolation Forest anomalies: {pct(m.anomaly.diabetes_rate_in_anomalies ?? 0)}.</p>
      <h3>Clusters (K-Means, k = {m.kmeans_selection.chosen_k})</h3>
      <table><thead><tr><th>Cluster</th><th>Share</th><th>Profile</th><th>Prediabetes</th><th>Diabetes</th></tr></thead>
        <tbody>{m.cluster_profiles.map((c) => (
          <tr key={c.cluster}><td>{c.cluster}</td><td>{pct(c.share)}</td><td>{c.label}</td><td>{pct(c.class_rates.Prediabetes)}</td><td>{pct(c.class_rates.Diabetes)}</td></tr>))}</tbody>
      </table>
      <p className="muted small">PCA: {m.pca.components_for_80pct} components keep 80% of variance; PC1 alone keeps {pct(m.pca.explained_variance_ratio[0])}.
        Hierarchical (Ward) silhouette {f3(m.hierarchical.ward_silhouette)}.</p>
    </>
  );
}

function Gallery({ m }) {
  const groups = ["EDA", "Models", "Unsupervised"];
  const [open, setOpen] = useState(null);
  return (
    <>
      {groups.map((g) => (
        <section key={g}>
          <h3>{g === "EDA" ? "Exploratory analysis" : g === "Models" ? "Supervised models" : "PCA, clustering and anomalies"}</h3>
          <div className="gallery">
            {m.plots.filter((p) => p.group === g).map((p) => (
              <button key={p.file} className="thumb" onClick={() => setOpen(p)}>
                <img src={`plots/${p.file}`} alt={p.title} loading="lazy" />
                <span>{p.title}</span>
              </button>
            ))}
          </div>
        </section>
      ))}
      {open && (
        <div className="lightbox" role="dialog" aria-modal="true" aria-label={open.title} onClick={() => setOpen(null)}>
          <figure onClick={(e) => e.stopPropagation()}>
            <img src={`plots/${open.file}`} alt={open.title} />
            <figcaption>{open.title} <button onClick={() => setOpen(null)}>Close</button></figcaption>
          </figure>
        </div>
      )}
    </>
  );
}

const TABS = [
  ["compare", "Model comparison", Comparison],
  ["confusion", "Confusion matrix", Confusion],
  ["features", "Feature importance", Importance],
  ["data", "Data, probability, clusters", DataStats],
  ["gallery", "Plot gallery", Gallery],
  ["git", "Git setup", GitGuide],
];

export default function Insights({ metrics }) {
  const [tab, setTab] = useState("compare");
  const Active = TABS.find((t) => t[0] === tab)[2];
  return (
    <section className="insights">
      <div className="tabs" role="tablist" aria-label="Project insights">
        {TABS.map(([id, label]) => (
          <button key={id} role="tab" aria-selected={tab === id} className={tab === id ? "tab on" : "tab"} onClick={() => setTab(id)}>{label}</button>
        ))}
      </div>
      <div className="tab-body" role="tabpanel">{metrics ? <Active m={metrics} /> : <p>Loading results…</p>}</div>
    </section>
  );
}
