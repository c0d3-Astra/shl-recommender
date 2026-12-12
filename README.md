# SHL Assessment Recommender

A small FastAPI service that chats with a hiring manager and recommends SHL assessments
(Individual Test Solutions only) from `data/shl_product_catalog.json`.

- `GET /health` → `{"status": "ok"}`
- `POST /chat` → takes the full conversation, returns `reply`, `recommendations` (0–10 items) and `end_of_conversation`

See [APPROACH.md](APPROACH.md) for how it works and [CONTRACT.md](CONTRACT.md) for the API rules.

## Project layout

```
app/
  main.py        FastAPI app, request/response models
  agent.py       prompt, LLM call, output validation, fallback
  catalog.py     loads the catalog, keyword (BM25) search, test-type codes
data/            SHL catalog JSON (unchanged)
sample_cases/    example conversations used for evaluation
scripts/
  evaluate.py            replays sample cases + behaviour probes, prints Recall@5
  validate_submission.sh contract checker from the starter repo
Dockerfile
```

## Run it

**1. Set your key**

```bash
cp .env.example .env
```

Edit `.env` and fill in `OPENAI_API_KEY` and `OPENAI_BASE_URL` (the LiteLLM key and URL).

The model defaults to `claude-haiku-5.5`. To test with another OpenAI-compatible provider, set
`LLM_MODEL` when you start the server. For example, with Groq, set `OPENAI_BASE_URL=https://api.groq.com/openai/v1` and
`LLM_MODEL=openai/gpt-oss-120b`. The evaluator does not set `LLM_MODEL`, so it always uses the default.

**2a. With Docker**

```bash
docker build -t shl-recommender .
```

```bash
docker run --env-file .env -p 8000:8000 shl-recommender
```

**2b. Without Docker**

```bash
pip install -r requirements.txt
```

```bash
set -a; source .env; set +a; uvicorn app.main:app --port 8000
```

## Try it

```bash
curl -s -X POST localhost:8000/chat -H 'Content-Type: application/json' -d '{"messages":[{"role":"user","content":"Hiring a mid-level Java developer who works with stakeholders"}]}'
```

## Evaluate

With the server running:

```bash
python scripts/evaluate.py --url http://localhost:8000
```

It prints Recall@5 for each sample case, the mean, and pass/fail for the behaviour probes
(results are also saved to `eval_results.json`).

Contract check (no LLM calls, costs nothing):

```bash
./scripts/validate_submission.sh
```
