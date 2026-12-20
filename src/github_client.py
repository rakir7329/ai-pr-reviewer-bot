"""Direct GitHub REST API wrapper built on `httpx` with retries and atomic PR reviews."""

from __future__ import annotations

import logging
import re
import time
from collections.abc import Callable, Sequence
from typing import Any, Literal

import httpx

from src.config import Settings
from src.schemas import (
    REVIEWER_MARKER,
    ExistingReview,
    ExistingReviewComment,
    InlineReviewComment,
)

logger = logging.getLogger(__name__)

_NEXT_LINK_RE = re.compile(r'<([^>]+)>;\s*rel="next"')
_RETRYABLE_STATUS_CODES: frozenset[int] = frozenset({429, 500, 502, 503, 504})


class GitHubAPIError(RuntimeError):
    """Raised when a GitHub REST API request fails after retries or with a client error."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = None,
        response_body: str = "",
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.response_body = response_body


def _extract_next_link(link_header: str | None) -> str | None:
    if not link_header:
        return None
    match = _NEXT_LINK_RE.search(link_header)
    return match.group(1) if match else None


def _default_422_fallback_append(inline_comments: Sequence[InlineReviewComment]) -> str:
    lines = ["", "### Downgraded Inline Findings (GitHub HTTP 422 Fallback)"]
    for comment in inline_comments:
        lines.append(f"- **`{comment.path}:{comment.line}`** — {comment.finding.title}")
    return "\n".join(lines)


def _ensure_reviewer_marker(body: str) -> str:
    if REVIEWER_MARKER in body:
        return body
    trimmed = body.rstrip()
    return f"{trimmed}\n\n{REVIEWER_MARKER}" if trimmed else REVIEWER_MARKER


class GitHubClient:
    """Typed GitHub REST API client supporting pagination, backoff, and atomic PR reviews."""

    def __init__(
        self,
        settings: Settings,
        *,
        client: httpx.Client | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        if settings.github_token is None or not settings.github_token.get_secret_value().strip():
            raise ValueError("GITHUB_TOKEN is required to initialize GitHubClient.")

        self._settings = settings
        self._sleep_fn = sleep_fn
        self._owns_client = client is None
        token = settings.github_token.get_secret_value().strip()
        self._client = client or httpx.Client(
            base_url=settings.github_api_url.rstrip("/"),
            timeout=settings.http_timeout_seconds,
            headers={
                "Authorization": f"Bearer {token}",
                "Accept": "application/vnd.github+json",
                "X-GitHub-Api-Version": "2022-11-28",
                "User-Agent": "ai-pr-reviewer/1.0",
            },
        )

    def __enter__(self) -> GitHubClient:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def close(self) -> None:
        """Close the underlying `httpx.Client` if owned by this instance."""
        if self._owns_client:
            self._client.close()

    def _compute_backoff(self, attempt: int, response: httpx.Response | None = None) -> float:
        if response is not None:
            retry_after = response.headers.get("retry-after")
            if retry_after is not None:
                try:
                    parsed = max(0.0, float(retry_after))
                    return min(self._settings.max_backoff_seconds, parsed)
                except ValueError:
                    pass
        delay = self._settings.backoff_base_seconds * (2**attempt)
        return min(self._settings.max_backoff_seconds, delay)

    def _request_with_retry(
        self,
        method: str,
        url: str,
        *,
        allow_422: bool = False,
        **kwargs: Any,
    ) -> httpx.Response:
        max_retries = self._settings.max_retries
        last_exc: Exception | None = None

        for attempt in range(max_retries + 1):
            try:
                response = self._client.request(method, url, **kwargs)
            except httpx.TransportError as exc:
                last_exc = exc
                if attempt >= max_retries:
                    raise GitHubAPIError(
                        f"GitHub transport error after {max_retries + 1} attempts: {exc}"
                    ) from exc
                delay = self._compute_backoff(attempt)
                logger.warning(
                    "GitHub transport error on %s %s; retrying in %.2fs", method, url, delay
                )
                self._sleep_fn(delay)
                continue

            if response.status_code in _RETRYABLE_STATUS_CODES:
                if attempt >= max_retries:
                    raise GitHubAPIError(
                        f"GitHub API returned HTTP {response.status_code} after retries.",
                        status_code=response.status_code,
                        response_body=response.text,
                    )
                delay = self._compute_backoff(attempt, response)
                logger.warning(
                    "GitHub API HTTP %d on %s %s; retrying in %.2fs",
                    response.status_code,
                    method,
                    url,
                    delay,
                )
                self._sleep_fn(delay)
                continue

            if response.status_code == 422 and allow_422:
                return response

            if response.is_error:
                raise GitHubAPIError(
                    f"GitHub API error HTTP {response.status_code}: {response.text}",
                    status_code=response.status_code,
                    response_body=response.text,
                )
            return response

        raise GitHubAPIError(f"GitHub request failed unexpectedly: {last_exc}")

    def _get_paginated(self, path: str) -> list[dict[str, Any]]:
        results: list[dict[str, Any]] = []
        next_url: str | None = path
        page = 1
        use_params = True
        visited_urls: set[str] = set()

        while next_url is not None:
            visit_key = f"{next_url}?page={page}" if use_params else next_url
            if visit_key in visited_urls:
                raise GitHubAPIError(f"Detected cyclic pagination Link header: {visit_key}")
            visited_urls.add(visit_key)

            kwargs: dict[str, Any] = (
                {"params": {"per_page": 100, "page": page}} if use_params else {}
            )
            response = self._request_with_retry("GET", next_url, **kwargs)
            payload = response.json()
            if not isinstance(payload, list):
                raise GitHubAPIError(
                    f"Expected JSON list from {next_url}, got {type(payload).__name__}",
                    status_code=response.status_code,
                    response_body=response.text,
                )

            items = [item for item in payload if isinstance(item, dict)]
            results.extend(items)

            link_header = response.headers.get("link")
            explicit_next = _extract_next_link(link_header)
            if explicit_next:
                next_url = explicit_next
                use_params = False
            elif link_header is None and len(items) == 100:
                page += 1
                next_url = path
                use_params = True
            else:
                next_url = None

        return results

    def fetch_pull_request_files(
        self,
        owner: str,
        repo: str,
        pull_number: int,
    ) -> list[dict[str, Any]]:
        """Fetch all changed files and patches for a pull request with pagination."""
        return self._get_paginated(f"/repos/{owner}/{repo}/pulls/{pull_number}/files")

    def fetch_existing_review_comments(
        self,
        owner: str,
        repo: str,
        pull_number: int,
    ) -> list[ExistingReviewComment]:
        """Fetch existing inline PR review comments to deduplicate across force-pushes."""
        raw_comments = self._get_paginated(f"/repos/{owner}/{repo}/pulls/{pull_number}/comments")
        comments: list[ExistingReviewComment] = []
        for item in raw_comments:
            user_data = item.get("user")
            login = user_data.get("login") if isinstance(user_data, dict) else None
            comments.append(
                ExistingReviewComment(
                    id=int(item["id"]),
                    path=item.get("path"),
                    line=item.get("line"),
                    original_line=item.get("original_line"),
                    body=str(item.get("body") or ""),
                    user_login=login,
                )
            )
        return comments

    def fetch_existing_reviews(
        self,
        owner: str,
        repo: str,
        pull_number: int,
    ) -> list[ExistingReview]:
        """Fetch existing top-level PR reviews for idempotency inspection."""
        raw_reviews = self._get_paginated(f"/repos/{owner}/{repo}/pulls/{pull_number}/reviews")
        reviews: list[ExistingReview] = []
        for item in raw_reviews:
            user_data = item.get("user")
            login = user_data.get("login") if isinstance(user_data, dict) else None
            reviews.append(
                ExistingReview(
                    id=int(item["id"]),
                    body=str(item.get("body") or ""),
                    state=str(item.get("state") or ""),
                    user_login=login,
                )
            )
        return reviews

    def submit_review(
        self,
        owner: str,
        repo: str,
        pull_number: int,
        *,
        body: str,
        inline_comments: Sequence[InlineReviewComment],
        event: Literal["COMMENT", "REQUEST_CHANGES"] = "COMMENT",
        fallback_summary_builder: Callable[[Sequence[InlineReviewComment]], str] | None = None,
    ) -> tuple[dict[str, Any], bool]:
        """Submit all findings as a single atomic PR review, falling back on HTTP 422."""
        endpoint = f"/repos/{owner}/{repo}/pulls/{pull_number}/reviews"
        review_body = _ensure_reviewer_marker(body)
        payload: dict[str, Any] = {
            "body": review_body,
            "event": event,
            "comments": [
                {
                    "path": comment.path,
                    "line": comment.line,
                    "side": comment.side,
                    "body": comment.body,
                }
                for comment in inline_comments
            ],
        }

        response = self._request_with_retry("POST", endpoint, allow_422=True, json=payload)
        if response.status_code != 422:
            data = response.json()
            return (data if isinstance(data, dict) else {"raw": data}), False

        if not inline_comments:
            raise GitHubAPIError(
                f"GitHub API rejected summary-only PR review with HTTP 422: {response.text}",
                status_code=422,
                response_body=response.text,
            )

        logger.warning(
            "GitHub API returned HTTP 422 for inline comments on PR #%d; "
            "downgrading inline findings into summary body and retrying.",
            pull_number,
        )
        if fallback_summary_builder is not None:
            fallback_body = fallback_summary_builder(inline_comments)
        else:
            fallback_body = f"{review_body}\n{_default_422_fallback_append(inline_comments)}"

        fallback_payload = {
            "body": _ensure_reviewer_marker(fallback_body),
            "event": event,
            "comments": [],
        }
        fallback_response = self._request_with_retry("POST", endpoint, json=fallback_payload)
        fallback_data = fallback_response.json()
        return (
            fallback_data if isinstance(fallback_data, dict) else {"raw": fallback_data}
        ), True
