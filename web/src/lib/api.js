export const API_URL = import.meta.env.VITE_API_URL || "http://localhost:8000";

async function withTimeout(promise, ms = 2500) {
  const ctrl = new AbortController();
  const t = setTimeout(() => ctrl.abort(), ms);
  try { return await promise(ctrl.signal); } finally { clearTimeout(t); }
}

export async function apiHealth() {
  try {
    const r = await withTimeout((signal) => fetch(`${API_URL}/health`, { signal }));
    return r.ok ? await r.json() : null;
  } catch { return null; }
}

export async function apiPredict(patient) {
  const r = await withTimeout((signal) => fetch(`${API_URL}/predict`, {
    method: "POST", headers: { "Content-Type": "application/json" },
    body: JSON.stringify(patient), signal,
  }), 6000);
  if (!r.ok) throw new Error(`API returned ${r.status}`);
  return r.json();
}

export async function loadJSON(path) {
  const r = await fetch(path);
  if (!r.ok) throw new Error(`Missing ${path}. Run python train_prediabetes.py first.`);
  return r.json();
}
