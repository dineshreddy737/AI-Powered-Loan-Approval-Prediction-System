# Architecture

Two independent Vercel projects from one GitHub repository.

- `frontend/`: Next.js App Router (TypeScript, Tailwind CSS, Recharts, Lucide)
- `backend/`: FastAPI inference, Pydantic validation, Joblib artifacts
- `machine_learning/`: reproducible offline sklearn training pipeline
- `.github/workflows/ci.yml`: training, API tests, and publishing model artifacts

Training runs in GitHub Actions, not on a Vercel function request or at server startup. The deployed backend reuses model artifacts across warm invocations. `NEXT_PUBLIC_API_URL` points the frontend at the actual backend URL. History uses browser session storage only. The public API has no authentication; deploy solely for educational fictional input.
