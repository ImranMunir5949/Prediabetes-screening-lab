const STEPS = [
  ["Set your identity once", `git config --global user.name "Your Name"
git config --global user.email "you@example.com"`],
  ["Start the repo and make the first commit", `cd prediabetes-ml
git init -b main
git add .gitignore README.md requirements.txt ml/ api/ train_prediabetes.py docs/ web/
git status            # check: no data/raw/*.csv, no node_modules, no .joblib
git commit -m "Initial commit: training pipeline, API and React app"`],
  ["Work on a branch", `git switch -c feature/knn-tuning
# ...edit code...
git add train_prediabetes.py
git commit -m "Tune KNN: compare euclidean vs manhattan"
git switch main
git merge feature/knn-tuning`],
  ["Push to GitHub", `git remote add origin https://github.com/<your-username>/prediabetes-ml.git
git push -u origin main`],
];

const CHECKLIST = [
  "git status shows only the files you meant to change",
  "No dataset CSV, model .joblib, node_modules or .env in the commit",
  "Training script still runs end to end",
  "Message says what changed and why, in the present tense",
  "One idea per commit (for example, \"Add SVM kernel comparison\")",
];

export default function GitGuide() {
  return (
    <div className="git">
      <p className="lede">
        The repo stores code and small JSON results. Raw data and trained models are rebuilt from code, so they stay out of Git
        (see <code>.gitignore</code>).
      </p>
      <h3>Repository layout</h3>
      <pre>{`prediabetes-ml/
├── train_prediabetes.py   training pipeline (all 11 ML topics)
├── ml/                    shared feature code + synthetic fallback
├── api/main.py            FastAPI inference server
├── web/                   Vite + React app
├── notebooks/             Kaggle notebook version
├── docs/                  viva guide, Git guide
├── data/raw/              CSV goes here (ignored)
└── artifacts/             metrics + plots (models ignored)`}</pre>
      <ol className="steps">
        {STEPS.map(([t, code]) => (
          <li key={t}><h3>{t}</h3><pre>{code}</pre></li>
        ))}
      </ol>
      <h3>Before every commit</h3>
      <ul className="checklist">{CHECKLIST.map((c) => <li key={c}>{c}</li>)}</ul>
    </div>
  );
}
