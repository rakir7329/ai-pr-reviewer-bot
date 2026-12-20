"""Strictly validated Pydantic schemas for diffs, LLM output, and PR reviews."""

from __future__ import annotations

from enum import StrEnum
from typing import ClassVar, Literal

from pydantic import BaseModel, ConfigDict, Field

REVIEWER_MARKER = "<!-- ai-pr-reviewer:v1 -->"
FINDING_MARKER_PREFIX = "<!-- ai-pr-reviewer:finding:"


class Severity(StrEnum):
    """Allowed finding severity levels ordered from highest to lowest."""

    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"


SEVERITY_RANK: dict[Severity, int] = {
    Severity.HIGH: 0,
    Severity.MEDIUM: 1,
    Severity.LOW: 2,
}


class FindingCategory(StrEnum):
    """Strictly constrained finding categories emitted by the review engine."""

    LOGICAL_BUG = "logical_bug"
    SECURITY_GAP = "security_gap"
    MISSING_EDGE_CASE_TEST = "missing_edge_case_test"


class ReviewFinding(BaseModel):
    """Single actionable finding returned by the LLM and validated strictly."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    file_path: str = Field(..., min_length=1)
    line_number: int = Field(..., ge=1)
    severity: Severity
    category: FindingCategory
    title: str = Field(..., min_length=1)
    explanation: str = Field(..., min_length=1)
    suggested_fix: str = Field(..., min_length=1)
    suggested_test_case: str = Field(..., min_length=1)


class LLMReviewResponse(BaseModel):
    """Top-level JSON contract expected from the OpenAI-compatible LLM."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    summary: str = Field(..., min_length=1)
    findings: list[ReviewFinding] = Field(default_factory=list)


class DiffHunk(BaseModel):
    """Single parsed unified diff hunk with exact right-side line numbers."""

    old_start: int = Field(..., ge=0)
    old_count: int = Field(..., ge=0)
    new_start: int = Field(..., ge=0)
    new_count: int = Field(..., ge=0)
    header: str
    lines: list[str] = Field(default_factory=list)
    valid_right_lines: set[int] = Field(default_factory=set)


class ParsedFileDiff(BaseModel):
    """Normalized representation of one changed file in a pull request."""

    path: str
    old_path: str | None = None
    status: Literal["added", "modified", "renamed", "deleted"] = "modified"
    is_binary: bool = False
    is_ignored: bool = False
    ignore_reason: str | None = None
    patch: str = ""
    hunks: list[DiffHunk] = Field(default_factory=list)
    valid_right_lines: set[int] = Field(default_factory=set)
    char_count: int = 0


class TestGapReport(BaseModel):
    """Deterministic mapping between modified `src/` files and `tests/` updates."""

    __test__: ClassVar[bool] = False

    modified_source_files: list[str] = Field(default_factory=list)
    modified_test_files: list[str] = Field(default_factory=list)
    untested_source_files: list[str] = Field(default_factory=list)
    matched_tests: dict[str, list[str]] = Field(default_factory=dict)


class DiffChunk(BaseModel):
    """Budgeted unit of annotated diff sent in a single LLM request."""

    chunk_index: int = Field(..., ge=1)
    total_chunks: int = Field(..., ge=1)
    files: list[ParsedFileDiff] = Field(default_factory=list)
    diff_text: str
    char_count: int = Field(..., ge=0)
    truncated: bool = False


class InlineReviewComment(BaseModel):
    """GitHub Pull Request Review inline comment targeting a valid right-side line."""

    path: str
    line: int = Field(..., ge=1)
    side: Literal["RIGHT"] = "RIGHT"
    body: str
    finding: ReviewFinding


class ExistingReviewComment(BaseModel):
    """Existing PR inline comment retrieved from GitHub to prevent duplicates."""

    id: int
    path: str | None = None
    line: int | None = None
    original_line: int | None = None
    body: str = ""
    user_login: str | None = None


class ExistingReview(BaseModel):
    """Existing PR review retrieved from GitHub for idempotency tracking."""

    id: int
    body: str = ""
    state: str = ""
    user_login: str | None = None


class ReviewOutput(BaseModel):
    """Complete pipeline result rendered for stdout and/or submitted to GitHub."""

    summary_markdown: str
    inline_comments: list[InlineReviewComment] = Field(default_factory=list)
    summary_findings: list[ReviewFinding] = Field(default_factory=list)
    findings: list[ReviewFinding] = Field(default_factory=list)
    deduplicated_count: int = 0
    downgraded_count: int = 0
    truncated_findings_count: int = 0
    test_gap_report: TestGapReport = Field(default_factory=TestGapReport)
    degraded: bool = False
    degraded_reasons: list[str] = Field(default_factory=list)
    truncated: bool = False
    has_high_severity: bool = False
    review_submitted: bool = False
    github_422_fallback_used: bool = False


class LLMChunkResult(BaseModel):
    """Outcome of reviewing one diff chunk, including graceful degradation state."""

    response: LLMReviewResponse
    degraded: bool = False
    repaired: bool = False
    degraded_reason: str | None = None
