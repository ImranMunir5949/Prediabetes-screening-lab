import { useEffect, useState } from "react";
import Insights from "./components/Insights.jsx";
import PatientForm, { DEFAULT_PATIENT } from "./components/PatientForm.jsx";
import Result from "./components/Result.jsx";
import { API_URL, apiHealth, apiPredict, loadJSON } from "./lib/api.js";
import { predictOffline } from "./lib/model.js";

export default function App() {
  const [patient, setPatient] = useState(DEFAULT_PATIENT);
  const [metrics, setMetrics] = useState(null);
  const [browserModel, setBrowserModel] = useState(null);
  const [samples, setSamples] = useState([]);
  const [api, setApi] = useState(null);          // health payload or null
  const [useApi, setUseApi] = useState(true);
  const [result, setResult] = useState(null);
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);
  const [loadError, setLoadError] = useState("");

  useEffect(() => {
    Promise.all([loadJSON("data/metrics.json"), loadJSON("data/browser_model.json"), loadJSON("data/sample_predictions.json")])
      .then(([m, b, s]) => { setMetrics(m); setBrowserModel(b); setSamples(s.samples); })
      .catch((e) => setLoadError(e.message));
    apiHealth().then(setApi);
  }, []);

  async function screen() {
    setBusy(true); setError("");
    try {
      if (useApi && api) {
        try {
          setResult(await apiPredict(patient));
          return;
        } catch {
          setApi(null); // API went down: fall through to offline
        }
      }
      if (!browserModel) throw new Error("Offline model not loaded. Run the training script to create web/public/data/.");
      setResult(predictOffline(patient, browserModel, metrics?.cluster_profiles));
    } catch (e) {
      setError(e.message);
    } finally {
      setBusy(false);
    }
  }

  const synthetic = metrics?.synthetic;

  return (
    <div className="page">
      <header className="masthead">
        <div className="title">
          <svg className="mark" viewBox="0 0 64 20" aria-hidden="true">
            <rect x="0" y="4" width="64" height="12" rx="2" className="mark-strip" />
            <rect x="26" y="5.5" width="10" height="9" className="mark-n" />
            <rect x="39" y="5.5" width="10" height="9" className="mark-p" />
            <rect x="52" y="5.5" width="10" height="9" className="mark-d" />
          </svg>
          <h1>Prediabetes screening lab</h1>
        </div>
        <p className="sub">
          From exploratory analysis to a served model: classifiers, regression, PCA, clustering and anomaly
          detection trained on CDC BRFSS 2015 survey answers.
        </p>
        <div className="status-row">
          <span className={`pill ${api ? "ok" : ""}`}>
            {api ? `API connected: ${api.classifier}` : `API offline (${API_URL}). Using the in-browser model.`}
          </span>
          {api && (
            <label className="toggle inline">
              <input type="checkbox" checked={useApi} onChange={(e) => setUseApi(e.target.checked)} />
              <span>Use API</span>
            </label>
          )}
          {metrics && <span className={`pill ${synthetic ? "warn" : ""}`}>
            {synthetic ? "Demo data: synthetic, same schema as Kaggle file" : "Data: Kaggle diabetes_012 BRFSS2015"}
          </span>}
        </div>
      </header>

      <div className="disclaimer" role="note">
        <b>Not a diagnosis.</b> This is an educational screening model built from survey answers. Prediabetes and diabetes
        are diagnosed with lab tests such as HbA1c or fasting glucose. Talk to a doctor about any health concern.
      </div>
      {loadError && <p className="error">{loadError}</p>}

      <main className="workbench">
        <PatientForm patient={patient} setPatient={setPatient} onSubmit={screen} busy={busy} samples={samples} />
        <Result result={result} error={error} pcaPoints={browserModel?.pca_points} />
      </main>

      <Insights metrics={metrics} />

      <footer>
        Dataset: Kaggle alexteboul/diabetes-health-indicators-dataset (CC0). Model results update when you rerun
        <code> python train_prediabetes.py</code>.
      </footer>
    </div>
  );
}
