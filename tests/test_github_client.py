"""Offline tests for `GitHubClient` using `respx` HTTP mocks."""

from __future__ import annotations

import json

import httpx
import pytest
import respx

from src.config import Settings
from src.github_client import GitHubAPIError, GitHubClient
from src.schemas import FindingCategory, InlineReviewComment, ReviewFinding, Severity


def _make_settings(*, max_retries: int = 2) -> Settings:
    return Settings(
        github_token="test-github-token",
        github_api_url="https://api.github.com",
        max_retries=max_retries,
        backoff_base_seconds=0.1,
        max_backoff_seconds=1.0,
    )


def _sample_inline_comment(line: int = 12) -> InlineReviewComment:
    finding = ReviewFinding(
        file_path="src/orders.py",
        line_number=line,
        severity=Severity.HIGH,
        category=FindingCategory.SECURITY_GAP,
        title="SQL injection vulnerability",
        explanation="User input interpolated into SQL query.",
        suggested_fix="Use parameterized SQL query.",
        suggested_test_case="Test payload `' OR '1'='1`.",
    )
    return InlineReviewComment(
        path="src/orders.py",
        line=line,
        side="RIGHT",
        body="Finding details",
        finding=finding,
    )


@respx.mock
def test_fetch_pull_request_files_follows_link_pagination() -> None:
    respx.get(
        "https://api.github.com/repos/acme/repo/pulls/7/files",
        params={"per_page": "100", "page": "1"},
    ).mock(
        return_value=httpx.Response(
            200,
            json=[{"filename": "src/a.py", "status": "modified", "patch": "@@ -1 +1 @@\n-a\n+b"}],
            headers={
                "Link": '<https://api.github.com/repos/acme/repo/pulls/7/files?page=2>; rel="next"'
            },
        )
    )
    respx.get(
        "https://api.github.com/repos/acme/repo/pulls/7/files",
        params={"page": "2"},
    ).mock(
        return_value=httpx.Response(
            200,
            json=[{"filename": "src/b.py", "status": "added", "patch": "@@ -0,0 +1 @@\n+c"}],
        )
    )

    with GitHubClient(_make_settings(), sleep_fn=lambda _: None) as client:
        files = client.fetch_pull_request_files("acme", "repo", 7)

    assert [f["filename"] for f in files] == ["src/a.py", "src/b.py"]


@respx.mock
def test_retry_backoff_on_429_and_5xx() -> None:
    sleeps: list[float] = []
    route = respx.get("https://api.github.com/repos/acme/repo/pulls/9/comments").mock(
        side_effect=[
            httpx.Response(429, headers={"Retry-After": "0.5"}, json={"message": "rate limit"}),
            httpx.Response(503, json={"message": "upstream unavailable"}),
            httpx.Response(
                200,
                json=[
                    {
                        "id": 101,
                        "path": "src/orders.py",
                        "line": 12,
                        "body": "Existing comment",
                        "user": {"login": "github-actions[bot]"},
                    }
                ],
            ),
        ]
    )

    with GitHubClient(_make_settings(max_retries=3), sleep_fn=sleeps.append) as client:
        comments = client.fetch_existing_review_comments("acme", "repo", 9)

    assert route.call_count == 3
    assert sleeps == [0.5, 0.2]
    assert len(comments) == 1
    assert comments[0].id == 101
    assert comments[0].user_login == "github-actions[bot]"


@respx.mock
def test_submit_review_posts_atomic_payload_with_marker() -> None:
    route = respx.post("https://api.github.com/repos/acme/repo/pulls/4/reviews").mock(
        return_value=httpx.Response(200, json={"id": 555, "state": "COMMENTED"})
    )

    with GitHubClient(_make_settings(), sleep_fn=lambda _: None) as client:
        resp, fallback_used = client.submit_review(
            "acme",
            "repo",
            4,
            body="## Summary",
            inline_comments=[_sample_inline_comment(12)],
        )

    assert fallback_used is False
    assert resp["id"] == 555
    assert route.call_count == 1
    sent = json.loads(route.calls[0].request.content.decode("utf-8"))
    assert sent["event"] == "COMMENT"
    assert "<!-- ai-pr-reviewer:v1 -->" in sent["body"]
    assert sent["comments"] == [
        {
            "path": "src/orders.py",
            "line": 12,
            "side": "RIGHT",
            "body": "Finding details",
        }
    ]


@respx.mock
def test_submit_review_422_falls_back_to_summary_only() -> None:
    route = respx.post("https://api.github.com/repos/acme/repo/pulls/4/reviews").mock(
        side_effect=[
            httpx.Response(422, json={"message": "Line could not be resolved"}),
            httpx.Response(200, json={"id": 777, "state": "COMMENTED"}),
        ]
    )

    with GitHubClient(_make_settings(), sleep_fn=lambda _: None) as client:
        resp, fallback_used = client.submit_review(
            "acme",
            "repo",
            4,
            body="## Summary",
            inline_comments=[_sample_inline_comment(999)],
        )

    assert fallback_used is True
    assert resp["id"] == 777
    assert route.call_count == 2
    second_payload = json.loads(route.calls[1].request.content.decode("utf-8"))
    assert second_payload["comments"] == []
    assert "src/orders.py:999" in second_payload["body"]
    assert "<!-- ai-pr-reviewer:v1 -->" in second_payload["body"]


@respx.mock
def test_raises_after_exhausting_retries() -> None:
    respx.get("https://api.github.com/repos/acme/repo/pulls/5/files").mock(
        return_value=httpx.Response(502, text="bad gateway")
    )

    with (
        GitHubClient(_make_settings(max_retries=1), sleep_fn=lambda _: None) as client,
        pytest.raises(GitHubAPIError) as exc_info,
    ):
        client.fetch_pull_request_files("acme", "repo", 5)

    assert exc_info.value.status_code == 502


@respx.mock
def test_cyclic_pagination_link_raises_error() -> None:
    respx.get("https://api.github.com/repos/acme/repo/pulls/8/files").mock(
        return_value=httpx.Response(
            200,
            json=[{"filename": "src/a.py", "status": "modified", "patch": "@@ -1 +1 @@\n-a\n+b"}],
            headers={
                "Link": '<https://api.github.com/repos/acme/repo/pulls/8/files?page=2>; rel="next"'
            },
        )
    )

    with (
        GitHubClient(_make_settings(), sleep_fn=lambda _: None) as client,
        pytest.raises(GitHubAPIError, match="cyclic pagination"),
    ):
        client.fetch_pull_request_files("acme", "repo", 8)
