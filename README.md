# LoanIntel AI — Intelligent Loan Eligibility Assessment System

An educational, portfolio-oriented machine learning system for exploring historical loan application outcomes with a Next.js frontend and a FastAPI inference backend. **Not for real credit decisions.**

## Features
- Multi-page responsive financial dashboard, applicant assessment, analytics and model performance
- Four tuned machine-learning models: Logistic Regression, Decision Tree, Random Forest, Support Vector Machine
- Reproducible train/test split, five-fold CV, model selection and actual held-out evaluation
- Model inference, local feature-replacement explanation, financial scenario simulator and EMI calculator
- Anonymous browser session history and aggregate CSV export
- GitHub Actions CI and separate Vercel frontend and backend deployments

## Dataset
Training uses a pinned 4,269-record historical loan approval CSV:
https://github.com/mukulkatewa/loan-approval-prediction/blob/c6b67d1908984ec2e3ce5d13f3c0cbdcbf3293a7/data/loan_approval_dataset.csv

**Provenance and redistribution license are not independently validated.** Data are downloaded only for training, not committed to this repository. Monetary source units have not been independently verified. The tool is not a regulated lending system.

## Local setup
Python 3.12+ and Node.js 20+ recommended.

```sh
python -m pip install -r machine_learning/requirements.txt
python machine_learning/train.py
python -m pip install -r backend/requirements.txt pytest httpx
cd backend
python -m pytest -q tests
uvicorn app:app --reload --port 8000
```

In a second terminal, from repository root:

```sh
cd frontend
npm install
# Set NEXT_PUBLIC_API_URL=http://localhost:8000 in frontend/.env.local
npm run dev
```

The frontend runs at http://localhost:3000, API documentation at http://localhost:8000/docs. On Windows PowerShell use `py` instead of `python` when applicable.

## Vercel deployment
Two projects connect to the **same GitHub repository** with production branch `main`:

1. Backend: root directory `backend`, framework FastAPI. CI produces and commits `backend/artifacts/` first.
2. Frontend: root directory `frontend`, framework Next.js; set `NEXT_PUBLIC_API_URL` to the actual backend HTTPS origin in Vercel Production. Redeploy frontend if the URL changes.

GitHub Actions automatically downloads source data, trains and evaluates all four models and publishes verified artifacts after tests pass.

## API routes
`GET /api/health`, `POST /api/predict`, `POST /api/explain`, `POST /api/simulate`, `GET /api/models`, `GET /api/models/metrics`, `GET /api/analytics`, `GET /api/features`, `GET /api/metadata`.

## Responsible AI
The system excludes identifiers and education from model features; other variables can still proxy protected characteristics. The historical dataset is not externally validated, the predicted scores are not calibrated lending probabilities, and there has been no legally sufficient fairness audit. Explanation values represent non-causal sensitivity. Never submit real applicant data.

See [MODEL_CARD.md](MODEL_CARD.md) and [architecture](docs/architecture.md).

Repository owner: [dineshreddy737](https://github.com/dineshreddy737).
