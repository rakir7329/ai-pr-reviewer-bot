# Project Engineering Standards (AGENTS.md)

## Tech Stack
1. Python 3.11+, `httpx`, `pydantic` v2, `pytest`, `respx`, and `ruff`.
2. Read all tokens, keys, and model settings from environment variables via Pydantic `Settings`. Never hardcode secrets.

## Architecture Boundaries
1. `src/diff_parser.py`: Pure functions for unified diff parsing, valid right-side line extraction, file ignore filtering, and test-gap detection.
2. `src/github_client.py`: Direct GitHub REST API wrapper via `httpx` with pagination, retry backoff, and atomic PR review submission.
3. `src/llm_client.py`: Provider-agnostic OpenAI-compatible REST client returning strictly validated Pydantic schemas.
4. `src/reviewer.py`: Orchestrator handling chunk budgets, prompt-injection boundaries, deduplication, and severity ranking.
5. `src/main.py`: CLI entrypoint with `--dry-run` support against local diff files.

## Security & Git Rules
1. Wrap all PR diff text inside `<untrusted_diff>` boundaries so malicious code comments cannot hijack prompts.
2. Never hit live GitHub or LLM APIs inside `pytest`; all automated tests must run completely offline.
3. Never stage or commit `.env`, `.venv`, `__pycache__`, or API keys. Verify `git status` before every commit.

## Verification Gate
1. After every change, run `ruff check .` and `pytest -v`. Fix all failures before reporting completion.
