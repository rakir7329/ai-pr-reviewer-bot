"""Offline tests for `PRReviewer` orchestration, deduplication, ranking, and fallbacks."""

from __future__ import annotations

import json

import httpx
import respx

from src.config import Settings
from src.github_client import GitHubClient
from src.reviewer import PRReviewer, finding_fingerprint
from src.schemas import (
    REVIEWER_MARKER,
    DiffChunk,
    ExistingReviewComment,
    FindingCategory,
    LLMChunkResult,
    LLMReviewResponse,
    ParsedFileDiff,
    ReviewFinding,
    Severity,
    TestGapReport,
)


class _FakeLLM:
    def __init__(self, findings_by_chunk: list[list[ReviewFinding]]) -> None:
        self._findings_by_chunk = findings_by_chunk
        self.calls: int = 0
        self.seen_test_gaps: list[TestGapReport] = []

    def review_chunk(self, chunk: DiffChunk, test_gap_report: TestGapReport) -> LLMChunkResult:
        self.calls += 1
        self.seen_test_gaps.append(test_gap_report)
        idx = min(chunk.chunk_index - 1, len(self._findings_by_chunk) - 1)
        return LLMChunkResult(
            response=LLMReviewResponse(
                summary=f"Chunk {chunk.chunk_index} summary",
                findings=self._findings_by_chunk[idx],
            )
        )


def _make_finding(
    *,
    file_path: str = "src/orders.py",
    line: int = 6,
    severity: Severity = Severity.MEDIUM,
    category: FindingCategory = FindingCategory.LOGICAL_BUG,
    title: str = "Unguarded division",
) -> ReviewFinding:
    return ReviewFinding(
        file_path=file_path,
        line_number=line,
        severity=severity,
        category=category,
        title=title,
        explanation="Detailed explanation.",
        suggested_fix="Add guard.",
        suggested_test_case="Test edge case.",
    )


def test_reviewer_ranks_severity_downgrades_out_of_hunk_and_deduplicates() -> None:
    parsed_files = [
        ParsedFileDiff(
            path="src/orders.py",
            patch="@@ -5,1 +5,3 @@\n x = 1\n+y = 2\n+z = 3",
            valid_right_lines={5, 6, 7},
            char_count=50,
        )
    ]

    low_inline = _make_finding(
        line=6,
        severity=Severity.LOW,
        category=FindingCategory.MISSING_EDGE_CASE_TEST,
        title="Missing edge test",
    )
    high_out_of_hunk = _make_finding(
        line=99,  # Not in valid_right_lines -> must downgrade to summary!
        severity=Severity.HIGH,
        category=FindingCategory.SECURITY_GAP,
        title="Hardcoded secret key",
    )
    already_posted = _make_finding(
        line=7,
        severity=Severity.MEDIUM,
        category=FindingCategory.LOGICAL_BUG,
        title="Duplicate bug",
    )
    fp = finding_fingerprint(already_posted)
    existing = [
        ExistingReviewComment(
            id=1,
            path="src/orders.py",
            line=7,
            body=f"Previous note\n<!-- ai-pr-reviewer:finding:{fp} -->",
        ),
        ExistingReviewComment(
            id=2,
            path="src/orders.py",
            line=8,
            body="Previous finding without marker: Missing null check",
        ),
    ]
    title_dup = _make_finding(
        line=8,
        severity=Severity.MEDIUM,
        category=FindingCategory.LOGICAL_BUG,
        title="Missing null check",
    )

    fake_llm = _FakeLLM([[low_inline, high_out_of_hunk, already_posted, title_dup, low_inline]])
    reviewer = PRReviewer(Settings(), llm_client=fake_llm)
    output = reviewer.review_parsed_files(parsed_files, existing_comments=existing)

    # Duplicate across chunks and against existing comments should be stripped
    assert output.deduplicated_count == 2
    assert len(output.findings) == 2
    # Severity ranking: HIGH before LOW
    assert [f.severity for f in output.findings] == [Severity.HIGH, Severity.LOW]
    assert output.has_high_severity is True
    # Line 6 stays inline; line 99 downgrades to summary
    assert [c.line for c in output.inline_comments] == [6]
    assert [f.line_number for f in output.summary_findings] == [99]
    assert output.downgraded_count == 1
    assert output.test_gap_report.untested_source_files == ["src/orders.py"]
    assert fake_llm.seen_test_gaps[0].untested_source_files == ["src/orders.py"]
    assert REVIEWER_MARKER in output.summary_markdown
    assert "Test Coverage Gap Check" in output.summary_markdown


def test_reviewer_skips_llm_when_all_files_ignored() -> None:
    ignored_only = [
        ParsedFileDiff(
            path="package-lock.json",
            is_ignored=True,
            ignore_reason="lockfile",
            patch="@@ -1 +1 @@\n-a\n+b",
        )
    ]
    fake_llm = _FakeLLM([[]])
    reviewer = PRReviewer(Settings(), llm_client=fake_llm)
    output = reviewer.review_parsed_files(ignored_only)

    assert fake_llm.calls == 0
    assert output.findings == []
    assert REVIEWER_MARKER in output.summary_markdown


@respx.mock
def test_reviewer_end_to_end_live_flow_with_422_fallback() -> None:
    respx.get("https://api.github.com/repos/acme/app/pulls/12/files").mock(
        return_value=httpx.Response(
            200,
            json=[
                {
                    "filename": "src/auth.py",
                    "status": "modified",
                    "patch": "@@ -10,1 +10,2 @@\n def login():\n+    pass",
                }
            ],
        )
    )
    respx.get("https://api.github.com/repos/acme/app/pulls/12/comments").mock(
        return_value=httpx.Response(200, json=[])
    )
    review_post = respx.post("https://api.github.com/repos/acme/app/pulls/12/reviews").mock(
        side_effect=[
            httpx.Response(422, json={"message": "Invalid line"}),
            httpx.Response(201, json={"id": 888, "state": "COMMENTED"}),
        ]
    )

    finding = _make_finding(
        file_path="src/auth.py",
        line=11,
        severity=Severity.HIGH,
        category=FindingCategory.SECURITY_GAP,
        title="Auth bypass",
    )
    settings = Settings(github_token="test-github-token", backoff_base_seconds=0.0)
    with GitHubClient(settings, sleep_fn=lambda _: None) as gh_client:
        reviewer = PRReviewer(settings, llm_client=_FakeLLM([[finding]]), github_client=gh_client)
        output = reviewer.review_pull_request("acme", "app", 12)

    assert review_post.call_count == 2
    assert output.review_submitted is True
    assert output.github_422_fallback_used is True
    assert output.inline_comments == []
    assert len(output.summary_findings) == 1
    second_req = json.loads(review_post.calls[1].request.content.decode("utf-8"))
    assert second_req["comments"] == []
    assert "Auth bypass" in second_req["body"]
