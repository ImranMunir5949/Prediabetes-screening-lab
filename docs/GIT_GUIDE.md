# Git for Beginners: is project ke liye

## Repo structure

```
prediabetes-ml/
├── train_prediabetes.py   # training pipeline (topics 1-11)
├── ml/                    # shared feature code + synthetic fallback
├── api/main.py            # FastAPI server
├── web/                   # Vite + React app
├── notebooks/             # Kaggle notebook
├── docs/                  # viva guide, ye Git guide
├── data/raw/              # CSV yahan (Git mein NAHI jata)
└── artifacts/             # metrics.json, plots (models .joblib Git mein NAHI)
```

Data aur trained models code se dobara ban jate hain, is liye `.gitignore` unhe bahar rakhta hai.
`kaggle.json` aur `.env` secrets hain. Inhe kabhi commit na karo.

## Pehli dafa setup

```bash
git config --global user.name "Your Name"
git config --global user.email "you@example.com"
```

## Repo banao aur pehla commit

```bash
cd prediabetes-ml
git init -b main
git add .
git status          # check: data/raw/*.csv, node_modules, *.joblib list mein NAHI hone chahiye
git commit -m "Initial commit: training pipeline, API and React app"
```

## Branch pe kaam

```bash
git switch -c feature/smote-experiment
# code edit karo...
git add train_prediabetes.py
git commit -m "Try SMOTE for prediabetes class"
git switch main
git merge feature/smote-experiment
git branch -d feature/smote-experiment
```

## GitHub pe push

Pehle GitHub pe khali repo banao (README ke baghair), phir:

```bash
git remote add origin https://github.com/ImranMunir5949/Prediabetes-screening-lab.git
git push -u origin main
```

## Rozana ke commands

| Command | Kaam |
|---|---|
| `git status` | kya badla, kya staged hai |
| `git diff` | exact line changes |
| `git log --oneline --graph` | history |
| `git restore <file>` | file ki uncommitted changes wapas (yeh changes kho jati hain) |
| `git pull` | remote se latest |

## Commit checklist

- [ ] `git status` mein sirf woh files hain jo badalni thi
- [ ] Koi CSV, `.joblib`, `node_modules`, `.env`, `kaggle.json` nahi
- [ ] `python train_prediabetes.py` ab bhi chalta hai
- [ ] Message batata hai kya badla aur kyun ("Add SVM kernel comparison")
- [ ] Ek commit = ek idea
