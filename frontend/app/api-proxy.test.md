# API reverse-proxy smoke checks

The frontend calls same-origin `/api/analytics`, `/api/models` and `/api/metadata`.
Next.js rewrites them to the FastAPI service configured through `API_BACKEND_URL`
(default `https://loanintel-ai-api.vercel.app`). This avoids cross-origin fetches.

After deploying, check:
- `https://loanintel-ai.vercel.app/api/health` returns `{"status":"ok","model":"ready"}`
- `https://loanintel-ai.vercel.app/api/analytics` returns `total` and `approved`
- `https://loanintel-ai.vercel.app/api/models` returns `winner` and `models`
- The dashboard loads real metrics on refresh.
- A fictional applicant assessment gets a model response.

If any request fails, check the actual HTTP status and FastAPI logs.
