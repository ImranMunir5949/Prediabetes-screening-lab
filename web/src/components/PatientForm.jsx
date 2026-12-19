import { ageCodeToLabel, ageYearsToCode } from "../lib/model.js";

export const DEFAULT_PATIENT = {
  HighBP: 1, HighChol: 1, CholCheck: 1, BMI: 31, Smoker: 0, Stroke: 0, HeartDiseaseorAttack: 0,
  PhysActivity: 0, Fruits: 1, Veggies: 1, HvyAlcoholConsump: 0, AnyHealthcare: 1, NoDocbcCost: 0,
  GenHlth: 3, MentHlth: 2, PhysHlth: 5, DiffWalk: 0, Sex: 1, Age: 9, Education: 5, Income: 6,
};

const YES_NO = [
  ["HighBP", "Told you have high blood pressure"],
  ["HighChol", "Told you have high cholesterol"],
  ["CholCheck", "Cholesterol checked in last 5 years"],
  ["HeartDiseaseorAttack", "Heart disease or heart attack"],
  ["Stroke", "Ever had a stroke"],
  ["DiffWalk", "Serious difficulty walking or climbing stairs"],
];
const HABITS = [
  ["PhysActivity", "Exercise in last 30 days (not job)"],
  ["Fruits", "Fruit at least once a day"],
  ["Veggies", "Vegetables at least once a day"],
  ["Smoker", "Smoked 100+ cigarettes in life"],
  ["HvyAlcoholConsump", "Heavy drinking"],
];
const ACCESS = [
  ["AnyHealthcare", "Has any health coverage"],
  ["NoDocbcCost", "Skipped a doctor because of cost"],
];
const GEN = ["Excellent", "Very good", "Good", "Fair", "Poor"];
const EDU = ["Never attended", "Grades 1–8", "Grades 9–11", "High school graduate", "Some college", "College graduate"];
const INC = ["< $10k", "$10–15k", "$15–20k", "$20–25k", "$25–35k", "$35–50k", "$50–75k", "$75k +"];

function Toggle({ name, label, value, onChange }) {
  return (
    <label className="toggle">
      <input type="checkbox" checked={value === 1} onChange={(e) => onChange(name, e.target.checked ? 1 : 0)} />
      <span>{label}</span>
    </label>
  );
}

export default function PatientForm({ patient, setPatient, onSubmit, busy, samples }) {
  const set = (k, v) => setPatient((p) => ({ ...p, [k]: v }));
  const num = (k, min, max) => (e) => {
    const v = Number(e.target.value);
    if (!Number.isNaN(v)) set(k, Math.min(max, Math.max(min, v)));
  };

  return (
    <form className="form" onSubmit={(e) => { e.preventDefault(); onSubmit(); }}>
      <div className="form-head">
        <h2>Patient answers</h2>
        {samples?.length > 0 && (
          <select aria-label="Load a test-set patient" defaultValue=""
            onChange={(e) => e.target.value !== "" && setPatient(samples[Number(e.target.value)].input)}>
            <option value="" disabled>Load a test-set patient</option>
            {samples.map((s, i) => (
              <option key={i} value={i}>Patient {i + 1} (actual: {s.actual}{s.anomaly ? ", unusual" : ""})</option>
            ))}
          </select>
        )}
      </div>
      <p className="hint">
        The model uses CDC survey answers only. This dataset has no glucose or HbA1c values,
        so lab results cannot be entered here.
      </p>

      <fieldset>
        <legend>Body and demographics</legend>
        <div className="grid2">
          <label className="field">BMI
            <input type="number" min="12" max="98" step="0.1" value={patient.BMI} onChange={num("BMI", 12, 98)} />
          </label>
          <label className="field">Age (years)
            <input type="number" min="18" max="99" defaultValue={patient.Age * 5 + 15}
              key={patient.Age} onBlur={(e) => set("Age", ageYearsToCode(Number(e.target.value) || 18))} />
            <small>Band {ageCodeToLabel(patient.Age)} (code {patient.Age})</small>
          </label>
          <label className="field">Sex
            <select value={patient.Sex} onChange={(e) => set("Sex", Number(e.target.value))}>
              <option value={0}>Female</option><option value={1}>Male</option>
            </select>
          </label>
          <label className="field">General health
            <select value={patient.GenHlth} onChange={(e) => set("GenHlth", Number(e.target.value))}>
              {GEN.map((g, i) => <option key={g} value={i + 1}>{g}</option>)}
            </select>
          </label>
          <label className="field">Bad physical-health days (of 30)
            <input type="number" min="0" max="30" value={patient.PhysHlth} onChange={num("PhysHlth", 0, 30)} />
          </label>
          <label className="field">Bad mental-health days (of 30)
            <input type="number" min="0" max="30" value={patient.MentHlth} onChange={num("MentHlth", 0, 30)} />
          </label>
          <label className="field">Education
            <select value={patient.Education} onChange={(e) => set("Education", Number(e.target.value))}>
              {EDU.map((g, i) => <option key={g} value={i + 1}>{g}</option>)}
            </select>
          </label>
          <label className="field">Household income
            <select value={patient.Income} onChange={(e) => set("Income", Number(e.target.value))}>
              {INC.map((g, i) => <option key={g} value={i + 1}>{g}</option>)}
            </select>
          </label>
        </div>
      </fieldset>

      <fieldset>
        <legend>Medical history</legend>
        {YES_NO.map(([k, l]) => <Toggle key={k} name={k} label={l} value={patient[k]} onChange={set} />)}
      </fieldset>
      <fieldset>
        <legend>Habits</legend>
        {HABITS.map(([k, l]) => <Toggle key={k} name={k} label={l} value={patient[k]} onChange={set} />)}
      </fieldset>
      <fieldset>
        <legend>Access to care</legend>
        {ACCESS.map(([k, l]) => <Toggle key={k} name={k} label={l} value={patient[k]} onChange={set} />)}
      </fieldset>

      <button className="primary" type="submit" disabled={busy}>{busy ? "Screening…" : "Run screening"}</button>
    </form>
  );
}
