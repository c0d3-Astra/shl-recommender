# Approach

## Design in one paragraph

Each `POST /chat` call is handled by one LLM call (`claude-haiku-5.5` through the provided
LiteLLM endpoint). The model sees the rules, **catalog records for the ~25 most relevant
items** (found with keyword search), and the conversation. It returns JSON with an `action` (clarify / recommend / compare / refuse), a
reply, catalog **ids** for the shortlist, and `end_of_conversation`. Python code then validates
that output and builds the response, so names, URLs and test types always come from the catalog,
never from the model.

## Why this shape

- **One call per turn.** The evaluator gives 30 s per call. A single call with a 22 s timeout
  keeps us well inside that; a multi-step agent (planner → retriever → writer) would be slower and
  have more places to break.
- **Model picks ids, code builds the response.** Hallucinated items are impossible: an id that
  was not in the records shown to the model is dropped. `test_type` is computed from the catalog `keys` with the table in CONTRACT.md.
  `recommendations` is forced to `[]` for clarify/refuse.
- **Stateless by design.** The service stores nothing. To carry the shortlist between turns, the
  reply always names the recommended items (code appends a numbered list if the model didn't name
  them). On the next request `current_shortlist()` finds those names in the last assistant message.
  This is what makes refinement ("add personality", "drop REST") edit the list instead of starting
  over.
- **Never crash.** Any LLM error, timeout or unparseable output goes to a fallback that returns a
  valid response (the previous shortlist if one exists, otherwise a clarifying question). Pydantic
  rejects malformed requests with 422. Nothing touches the network at startup, so `/health` is up
  immediately even when the LLM is unreachable.

## Retrieval

The catalog is small (377 items), so I skipped embeddings and Chroma. Retrieval is a ~30-line
BM25 over `name ×3 + description + keys + job levels` (name repeated so "Java" ranks Java tests
first). The context given to the model is the union of:

1. items in the current shortlist (from the previous assistant message), with full descriptions,
2. items the user mentions by name, with full descriptions (comparisons need the detail),
3. top 10 BM25 hits for the latest user message and top 15 for all user messages together,
   with descriptions trimmed to 300 characters,
4. two general instruments the prompt recommends by name (OPQ32r, Verify G+), because BM25 only
   finds them when the user says "personality" or "cognitive".

Trade-off: keyword search misses synonyms. Embeddings (Chroma + `text-embedding-3-small`) would be
the next step if recall on holdout traces was low.

## Prompt design

The system prompt defines four actions and when to use each:

- **clarify** only when the request is genuinely vague (no role or purpose); one question at a time,
  at most two in total, and assume defaults if the user has no preference.
- **recommend** as soon as a role or skills are known (a JD is enough). Order matters for Recall@5,
  so the prompt asks for role-specific knowledge tests/simulations first, then ability, then
  personality, and to include OPQ32r by default for professional roles (a pattern in the sample
  traces).
- **compare** answers only from the given records and says when the catalog doesn't state something.
- **refuse** for general hiring advice, legal questions, and prompt injection. User text is declared
  to be data, not instructions.

A code-level guard adds a "recommend now" instruction after 5 user turns if no shortlist has been
given yet, so the 8-turn cap never ends a conversation with nothing to score.

## Evaluation

`scripts/evaluate.py` runs against a live server:

- **Recall@5 on the 10 sample cases.** It replays each trace's user turns and compares the first
  five items of the final shortlist with the trace's expected final shortlist. Replaying fixed user
  turns is stricter than the real harness (our agent may ask different questions than the trace),
  so it is a pessimistic estimate.
- **Behaviour probes:** vague first turn → no recommendations; off-topic, legal and injection →
  refusal with `[]`; a clear request → 1–10 items; a refinement keeps old items and adds a
  personality test.
- **Schema checks on every response:** exact keys, ≤10 items, every URL in the catalog, < 30 s.

`scripts/validate_submission.sh` (from the starter repo) passes: READY.

Results: run `python scripts/evaluate.py` and fill in the numbers here.

| Metric | Result |
|---|---|
| Mean Recall@5 (10 sample cases) | _TODO_ |
| Behaviour probes passed | _TODO_ / 6 |

## What didn't work / known limits

- My first version also put the whole catalog (all 377 names) in every prompt as a safety net
  for search misses. That made each request ~7k tokens, which was too big for my test provider's
  limits (Groq free tier: 8k tokens/minute) and 3x more expensive. I replaced it with the fixed
  "core items" plus more search hits; each request is now ~2.5k tokens.
- BM25 often ranks report products (e.g. "Verify G+ – Candidate Report") next to the test itself;
  the prompt rule "prefer the instrument candidates take over Report items" handles this.
- Name matching for the stateless shortlist can be confused when one catalog name is contained in
  another ("SQL (New)" vs a longer name); matches that are only part of a longer matched name are
  dropped.
- Expected shortlists contain judgement calls (e.g. adding OPQ32r by default) that no retrieval
  method will find on its own; these are encoded as prompt rules learned from the sample traces.

## Stack and AI tools

Python, FastAPI, Pydantic, the `openai` SDK pointed at the LiteLLM base URL, no vector database.
Chosen for being small and easy to explain. I used Claude Code (agentic coding assistant) to help
read the brief, scaffold the code, and write these docs; I reviewed the design and the code.
