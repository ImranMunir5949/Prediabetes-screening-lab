import { CLASS_NAMES } from "../lib/model.js";

const pct = (v) => `${(v * 100).toFixed(1)}%`;

// The memorable element: a urine/glucose test strip. Each pad's colour depth = class probability.
function TestStrip({ result }) {
  return (
    <div className="strip" role="img"
      aria-label={`Predicted ${result.predicted}. ${CLASS_NAMES.map((c) => `${c} ${pct(result.probabilities[c])}`).join(", ")}`}>
      <div className="strip-handle" />
      {CLASS_NAMES.map((c) => {
        const p = result.probabilities[c];
        const on = c === result.predicted;
        return (
          <div key={c} className={`pad pad-${c.toLowerCase()} ${on ? "pad-on" : ""}`}>
            <div className="pad-fill" style={{ opacity: 0.12 + 0.88 * p }} />
            <span className="pad-name">{c}</span>
            <span className="pad-p">{pct(p)}</span>
          </div>
        );
      })}
    </div>
  );
}

export function PcaMap({ points, you, size = 300 }) {
  if (!points?.length) return null;
  const xs = points.map((p) => p.x), ys = points.map((p) => p.y);
  const [x0, x1] = [Math.min(...xs), Math.max(...xs)];
  const [y0, y1] = [Math.min(...ys), Math.max(...ys)];
  const W = size, H = size * 0.72, pad = 14;
  const sx = (x) => pad + ((x - x0) / (x1 - x0)) * (W - 2 * pad);
  const sy = (y) => H - pad - ((y - y0) / (y1 - y0)) * (H - 2 * pad);
  const cls = ["normal", "prediabetes", "diabetes"];
  const ordered = [...points].sort((a, b) => (a.c === 1) - (b.c === 1));
  return (
    <svg className="pca" viewBox={`0 0 ${W} ${H}`} role="img" aria-label="PCA map of test patients with your position">
      {ordered.map((p, i) => <circle key={i} cx={sx(p.x)} cy={sy(p.y)} r={p.c === 1 ? 2.4 : 1.8} className={`dot dot-${cls[p.c]}`} />)}
      {you && (
        <g transform={`translate(${sx(Math.min(x1, Math.max(x0, you[0])))},${sy(Math.min(y1, Math.max(y0, you[1])))})`}>
          <circle r="9" className="you-ring" />
          <circle r="3.5" className="you-dot" />
        </g>
      )}
      <text x={W - pad} y={H - 3} className="axis" textAnchor="end">PC1</text>
      <text x={4} y={pad} className="axis">PC2</text>
    </svg>
  );
}

export default function Result({ result, error, pcaPoints }) {
  if (error) return <section className="result empty"><p className="error">{error}</p></section>;
  if (!result) {
    return (
      <section className="result empty">
        <p>Fill in the answers and run the screening. The strip shows how likely each class is.</p>
      </section>
    );
  }
  const rates = result.cluster_class_rates;
  return (
    <section className="result" aria-live="polite">
      <div className="result-head">
        <div>
          <p className="muted">Screening estimate</p>
          <h2 className={`status status-${result.predicted.toLowerCase()}`}>{result.predicted}</h2>
        </div>
        <p className="source">
          {result.source === "api" ? "Served by API" : "Computed offline in the browser"}<br />
          <span className="muted">{result.model}</span>
        </p>
      </div>

      <TestStrip result={result} />

      <dl className="facts">
        <div>
          <dt>Risk score</dt>
          <dd>
            <span><span className="big">{result.risk_score.toFixed(1)}</span><span className="muted"> / 100</span></span>
            <div className="track"><div className="track-fill" style={{ width: `${result.risk_score}%` }} /></div>
            <small>Regression on the 0/1/2 label, scaled. Not an HbA1c value.</small>
          </dd>
        </div>
        <div>
          <dt>Unusual record</dt>
          <dd>
            <span className={`big ${result.anomaly ? "flag" : ""}`}>{result.anomaly ? "Yes" : "No"}</span>
            <small>
              {result.source === "api"
                ? `Isolation Forest score ${result.anomaly_score.toFixed(3)} (higher = more unusual)`
                : `Largest z-score ${result.anomaly_score.toFixed(2)}; flagged above 3`}
            </small>
          </dd>
        </div>
        <div>
          <dt>Similar group</dt>
          <dd>
            <span className="big">Cluster {result.cluster}</span>
            <small>{result.cluster_label}</small>
            {rates && <small>In this group: {pct(rates.Prediabetes)} prediabetes, {pct(rates.Diabetes)} diabetes</small>}
          </dd>
        </div>
      </dl>

      <div className="pca-wrap">
        <PcaMap points={pcaPoints} you={result.pca} />
        <p className="muted small">
          Where this patient sits on the first two principal components, among 1,200 test patients.
          Ringed point is this patient at ({result.pca[0].toFixed(2)}, {result.pca[1].toFixed(2)}).
        </p>
      </div>
    </section>
  );
}
