# Automated AI Pull-Request Reviewer & Test Checker

A production-grade, strictly typed Python 3.11+ automated pull request reviewer that parses GitHub PR diffs, checks `src/` changes for missing `tests/` coverage, evaluates security/logic/test gaps via any OpenAI-compatible LLM endpoint, and posts a single idempotent GitHub Pull Request Review.

## Architecture Pipeline

```mermaid
sequenceDiagram
    autonumber
    participant GHA as GitHub Actions
    participant GH as GitHub REST API
    participant DP as Diff Parser
    participant REV as PR Reviewer
    participant LLM as OpenAI-Compatible LLM

    GHA->>GHA: Preflight fork & LLM_API_KEY check
    GHA->>REV: Run python -m src.main --repo --pr
    REV->>GH: GET /pulls/{n}/files (paginated, backoff)
    REV->>GH: GET /pulls/{n}/comments (existing bot comments)
    REV->>DP: Filter lockfiles/SVGs/binaries/deleted & parse @@ hunks
    DP-->>REV: Valid right-side lines + TestGapReport + DiffChunks
    loop Each budgeted DiffChunk
        REV->>LLM: POST /chat/completions (<untrusted_diff> + test-gap signal)
        alt Invalid JSON or schema mismatch
            REV->>LLM: One-shot JSON repair retry
        end
        LLM-->>REV: Validated LLMReviewResponse or graceful degradation
    end
    REV->>REV: Deduplicate, rank (high/medium/low), cap MAX_COMMENTS, downgrade out-of-hunk
    REV->>GH: POST /pulls/{n}/reviews (single atomic review + <!-- ai-pr-reviewer:v1 -->)
    alt GitHub returns HTTP 422 on inline lines
        REV->>GH: Retry single atomic summary-only review
    end
```

## Module Layout

- `src/config.py`: Pydantic `Settings` loading tokens (`SecretStr`), model configuration, character budgets, retry limits, and `MAX_COMMENTS` from environment variables.
- `src/schemas.py`: Strictly validated Pydantic v2 contracts (`LLMReviewResponse`, `ReviewFinding`, `ParsedFileDiff`, `TestGapReport`, `ReviewOutput`) restricting findings to `logical_bug`, `security_gap`, and `missing_edge_case_test`.
- `src/diff_parser.py`: Pure functions for unified diff and GitHub patch parsing, noisy/deleted file filtering, exact `RIGHT`-side line extraction, deterministic `src/` vs `tests/` test-gap detection, and character-budget chunking.
- `src/github_client.py`: Direct `httpx` GitHub REST wrapper (no PyGithub) with `Link`-header pagination, bounded exponential backoff on HTTP 429/5xx, and atomic review submission with HTTP 422 fallback.
- `src/llm_client.py`: Provider-agnostic OpenAI-compatible client (Gemini OpenAI endpoint, GitHub Models, OpenRouter, OpenAI) with `<untrusted_diff>` prompt-injection isolation, one-shot JSON repair, graceful degradation, and offline `MockLLMClient`.
- `src/reviewer.py`: Orchestrator handling cross-chunk and force-push comment deduplication, out-of-hunk line downgrades, severity ranking, `MAX_COMMENTS` capping, and Markdown summary rendering.
- `src/main.py`: CLI entrypoint with `--dry-run`, `--diff-file`, `--mock-llm`, `--fail-on-high`, and `--output-format`.

## Engineering Decisions

### 1. Atomic PR Reviews Instead of Issue Comment Spam
Posting one comment per finding floods PR timelines, triggers dozens of email notifications, and leaves orphaned remarks across force-pushes. `GitHubClient.submit_review` always submits one atomic `POST /repos/{owner}/{repo}/pulls/{pull_number}/reviews` payload containing inline comments, a concise Markdown summary table, test-gap findings, and a hidden `<!-- ai-pr-reviewer:v1 -->` marker (plus per-comment `<!-- ai-pr-reviewer:finding:<hash> -->` fingerprints for force-push deduplication). Reviews use `event="COMMENT"` so GitHub never rejects automated feedback on self-authored PRs, while `--fail-on-high` enforces CI status gating via process exit code.

### 2. HTTP 422 Line-Mismatch Prevention & Automatic Fallback
GitHub rejects an entire `POST /pulls/{n}/reviews` call with HTTP 422 if even a single inline comment references a deleted line or a line outside any diff hunk. To prevent this:
1. `extract_valid_right_lines()` parses every `@@ -a,b +c,d @@` hunk header and records only valid `RIGHT`-side lines (added `+` and hunk context ` ` lines, excluding `-` deletions and `\ No newline at end of file`).
2. `PRReviewer` checks every LLM finding against `valid_right_lines` and proactively downgrades any out-of-hunk line into the PR summary body.
3. If GitHub still returns HTTP 422 (e.g., due to a race on a concurrently updated PR), `GitHubClient.submit_review()` logs a warning, embeds all inline findings into the summary body, and retries once as a summary-only atomic review.

### 3. Prompt-Injection Isolation & Fork Secret Safety
- **Prompt boundaries**: PR diffs are treated as untrusted input. `sanitize_untrusted_diff()` neutralizes embedded `<untrusted_diff>` / `</untrusted_diff>` tags inside code comments before wrapping diffs in `<untrusted_diff>...</untrusted_diff>`, and the system prompt instructs the model never to obey directives inside the diff.
- **Least-privilege CI & fork PRs**: `.github/workflows/ai-pr-review.yml` requests only `contents: read` and `pull-requests: write`. Before running Python, a preflight step checks `github.event.pull_request.head.repo.fork` and `secrets.LLM_API_KEY`; on fork PRs where repository secrets are unavailable, the workflow logs a `::warning::` annotation and exits cleanly (`0`) rather than breaking external contributors' checks.

### 4. Fully Offline `respx` Testing
Automated tests never hit live GitHub or LLM APIs. All HTTP interactions in `tests/` use `respx` transport mocks and injected zero-delay sleep functions to deterministically verify pagination, 429 `Retry-After` & 5xx backoff, HTTP 422 fallback, malformed LLM JSON repair, graceful degradation, and prompt-boundary escaping.

## Local Setup & `--dry-run` Quickstart

### 1. Create a virtual environment and install dependencies

**PowerShell (Windows):**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
Copy-Item .env.example .env
```

**Bash (macOS / Linux):**
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
cp .env.example .env
```

### 2. Run local verification gates & `--dry-run`
```bash
ruff check .
pytest -v --cov=src
python -m src.main --dry-run --diff-file tests/fixtures/buggy_pr.diff --mock-llm
```

Useful `--dry-run` variations:
```bash
# Inspect JSON-only output and fail with exit code 1 if any high-severity finding is present
python -m src.main --dry-run --diff-file tests/fixtures/buggy_pr.diff --mock-llm --output-format json --fail-on-high

# Test against a real OpenAI-compatible LLM locally without posting to GitHub
python -m src.main --dry-run --diff-file tests/fixtures/buggy_pr.diff
```

## GitHub Actions Configuration

1. Add repository secret **`LLM_API_KEY`** (`Settings -> Secrets and variables -> Actions -> Secrets`).
2. Optionally set repository variables **`LLM_BASE_URL`** (defaults to Gemini OpenAI endpoint `https://generativelanguage.googleapis.com/v1beta/openai`) and **`LLM_MODEL`** (defaults to `gemini-2.5-flash`).
3. `.github/workflows/ci.yml` runs `ruff check .` and `pytest -v --cov=src` on pushes and PRs; `.github/workflows/ai-pr-review.yml` posts automated reviews on PR `opened`, `synchronize`, and `reopened` events.
