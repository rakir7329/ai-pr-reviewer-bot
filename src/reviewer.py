"""Review orchestrator coordinating diff parsing, LLM calls, deduplication, and submission."""

from __future__ import annotations

import hashlib
from collections.abc import Sequence

from src.config import Settings
from src.diff_parser import (
    build_diff_chunks,
    detect_test_gaps,
    normalize_diff_path,
    parse_github_files,
    parse_unified_diff,
)
from src.github_client import GitHubClient
from src.llm_client import LLMReviewerProtocol
from src.schemas import (
    FINDING_MARKER_PREFIX,
    REVIEWER_MARKER,
    SEVERITY_RANK,
    ExistingReviewComment,
    InlineReviewComment,
    ParsedFileDiff,
    ReviewFinding,
    ReviewOutput,
    Severity,
    TestGapReport,
)


def finding_fingerprint(finding: ReviewFinding) -> str:
    """Compute a deterministic short hash identifying a finding across pushes."""
    normalized_path = normalize_diff_path(finding.file_path)
    raw_key = (
        f"{normalized_path}|{finding.line_number}|"
        f"{finding.category.value}|{finding.title.strip().lower()}"
    )
    return hashlib.sha256(raw_key.encode("utf-8")).hexdigest()[:12]


def format_inline_comment_body(finding: ReviewFinding) -> str:
    """Render an inline GitHub PR comment with embedded idempotency fingerprint."""
    fp = finding_fingerprint(finding)
    return (
        f"**[{finding.severity.value.upper()}] `{finding.category.value}` — {finding.title}**\n\n"
        f"{finding.explanation}\n\n"
        f"**Suggested Fix:**\n{finding.suggested_fix}\n\n"
        f"**Suggested Test Case:**\n{finding.suggested_test_case}\n\n"
        f"{FINDING_MARKER_PREFIX}{fp} -->"
    )


def _is_duplicate_against_existing(
    finding: ReviewFinding,
    existing_comments: Sequence[ExistingReviewComment],
) -> bool:
    """Detect whether a finding already matches an existing PR review comment."""
    fp = finding_fingerprint(finding)
    fp_marker = f"{FINDING_MARKER_PREFIX}{fp} -->"
    norm_path = normalize_diff_path(finding.file_path)
    norm_title = finding.title.strip().lower()

    for existing in existing_comments:
        if fp_marker in existing.body:
            return True

        existing_path = normalize_diff_path(existing.path) if existing.path else None
        existing_line = existing.line if existing.line is not None else existing.original_line
        if (
            existing_path == norm_path
            and existing_line == finding.line_number
            and norm_title in existing.body.lower()
        ):
            return True

    return False


def _sort_findings(findings: Sequence[ReviewFinding]) -> list[ReviewFinding]:
    """Rank findings deterministically from highest severity to lowest."""
    return sorted(
        findings,
        key=lambda f: (
            SEVERITY_RANK[f.severity],
            normalize_diff_path(f.file_path),
            f.line_number,
            f.category.value,
            f.title.lower(),
        ),
    )


def _deduplicate_chunk_findings(findings: Sequence[ReviewFinding]) -> list[ReviewFinding]:
    """Deduplicate identical findings emitted across overlapping/split chunks."""
    deduped: dict[tuple[str, int, str, str], ReviewFinding] = {}
    for finding in findings:
        norm_path = normalize_diff_path(finding.file_path)
        normalized = finding.model_copy(update={"file_path": norm_path})
        key = (
            norm_path,
            normalized.line_number,
            normalized.category.value,
            normalized.title.strip().lower(),
        )
        existing = deduped.get(key)
        if existing is None or (
            SEVERITY_RANK[normalized.severity] < SEVERITY_RANK[existing.severity]
        ):
            deduped[key] = normalized
    return list(deduped.values())


def _escape_md_cell(value: str) -> str:
    return value.replace("|", "\\|").replace("\n", " ").strip()


def _format_summary_finding_block(finding: ReviewFinding, *, note: str | None = None) -> str:
    note_suffix = f" *({note})*" if note else ""
    return (
        f"- **[{finding.severity.value.upper()}] `{finding.category.value}`** "
        f"`{finding.file_path}:{finding.line_number}` — **{finding.title}**{note_suffix}\n"
        f"  - **Why:** {finding.explanation}\n"
        f"  - **Suggested Fix:** {finding.suggested_fix}\n"
        f"  - **Suggested Test:** {finding.suggested_test_case}"
    )


def render_review_markdown(
    *,
    chunk_summaries: Sequence[str],
    inline_comments: Sequence[InlineReviewComment],
    summary_findings: Sequence[ReviewFinding],
    test_gap_report: TestGapReport,
    deduplicated_count: int,
    truncated: bool,
    degraded: bool,
    degraded_reasons: Sequence[str],
    truncated_findings_count: int = 0,
    max_comments: int = 10,
    extra_downgraded_comments: Sequence[InlineReviewComment] = (),
) -> str:
    """Render concise Markdown review body including table, test gaps, and marker."""
    lines: list[str] = ["## Automated AI Pull Request Review", ""]

    if chunk_summaries:
        lines.append("### Overview")
        for summary in chunk_summaries:
            lines.append(f"- {summary.strip()}")
        lines.append("")

    inline_rows: list[tuple[ReviewFinding, str]] = [
        (c.finding, "Inline") for c in inline_comments if c not in extra_downgraded_comments
    ]
    downgraded_from_422 = [c.finding for c in extra_downgraded_comments]
    all_summary_findings = [*summary_findings, *downgraded_from_422]
    all_rows: list[tuple[ReviewFinding, str]] = [
        *inline_rows,
        *[(f, "Summary (out-of-hunk / fallback)") for f in all_summary_findings],
    ]
    all_rows.sort(
        key=lambda item: (
            SEVERITY_RANK[item[0].severity],
            item[0].file_path,
            item[0].line_number,
        )
    )

    if all_rows:
        lines.extend(
            [
                "### Findings Summary",
                "",
                "| Severity | Category | File | Line | Title | Placement |",
                "| --- | --- | --- | ---: | --- | --- |",
            ]
        )
        for finding, placement in all_rows:
            lines.append(
                f"| `{finding.severity.value.upper()}` "
                f"| `{finding.category.value}` "
                f"| `{_escape_md_cell(finding.file_path)}` "
                f"| {finding.line_number} "
                f"| {_escape_md_cell(finding.title)} "
                f"| {placement} |"
            )
        lines.append("")
    else:
        lines.extend(
            [
                "### Findings Summary",
                "",
                "No logical bugs, security gaps, or missing edge-case tests detected.",
                "",
            ]
        )

    if all_summary_findings:
        lines.extend(["### Summary-Only Findings (Out-of-Hunk or Fallback)", ""])
        for finding in _sort_findings(all_summary_findings):
            lines.append(
                _format_summary_finding_block(
                    finding,
                    note="line outside diff hunk or downgraded on API fallback",
                )
            )
        lines.append("")

    if test_gap_report.untested_source_files:
        lines.extend(["### Test Coverage Gap Check", ""])
        lines.append("Modified `src/` files without matching updates under `tests/`:")
        for src_path in test_gap_report.untested_source_files:
            lines.append(f"- `{src_path}`")
        lines.append("")

    notices: list[str] = []
    if deduplicated_count > 0:
        notices.append(
            f"Skipped {deduplicated_count} finding(s) already present in existing PR comments."
        )
    if truncated:
        notices.append(
            "Diff exceeded `MAX_DIFF_CHARS` and was safely truncated to stay within budget."
        )
    if truncated_findings_count > 0:
        notices.append(
            f"Truncated {truncated_findings_count} lower-priority finding(s) to stay "
            f"within `MAX_COMMENTS={max_comments}`."
        )
    if degraded:
        detail = "; ".join(degraded_reasons) if degraded_reasons else "LLM validation failure"
        notices.append(f"Partial/degraded review: {detail}")

    if notices:
        lines.extend(["### Pipeline Notices", ""])
        for notice in notices:
            lines.append(f"- {notice}")
        lines.append("")

    lines.append(REVIEWER_MARKER)
    return "\n".join(lines)


class PRReviewer:
    """Orchestrates parsing, test-gap analysis, LLM chunk review, and atomic submission."""

    def __init__(
        self,
        settings: Settings,
        llm_client: LLMReviewerProtocol,
        github_client: GitHubClient | None = None,
    ) -> None:
        self._settings = settings
        self._llm_client = llm_client
        self._github_client = github_client

    def review_parsed_files(
        self,
        parsed_files: Sequence[ParsedFileDiff],
        *,
        existing_comments: Sequence[ExistingReviewComment] = (),
    ) -> ReviewOutput:
        """Run the full offline-capable review pipeline on parsed diff models."""
        test_gap_report = detect_test_gaps(parsed_files)
        chunks, truncated = build_diff_chunks(
            parsed_files,
            max_diff_chars=self._settings.max_diff_chars,
            chunk_char_budget=self._settings.chunk_char_budget,
        )

        if not chunks:
            summary_md = render_review_markdown(
                chunk_summaries=["No reviewable source changes remained after filtering."],
                inline_comments=[],
                summary_findings=[],
                test_gap_report=test_gap_report,
                deduplicated_count=0,
                truncated=False,
                degraded=False,
                degraded_reasons=[],
            )
            return ReviewOutput(
                summary_markdown=summary_md,
                test_gap_report=test_gap_report,
            )

        raw_findings: list[ReviewFinding] = []
        chunk_summaries: list[str] = []
        degraded = False
        degraded_reasons: list[str] = []

        for chunk in chunks:
            chunk_result = self._llm_client.review_chunk(chunk, test_gap_report)
            chunk_summaries.append(chunk_result.response.summary)
            raw_findings.extend(chunk_result.response.findings)
            if chunk_result.degraded:
                degraded = True
                if chunk_result.degraded_reason:
                    degraded_reasons.append(chunk_result.degraded_reason)

        unique_findings = _sort_findings(_deduplicate_chunk_findings(raw_findings))
        file_map = {f.path: f for f in parsed_files if not f.is_ignored}

        non_duplicate_findings: list[ReviewFinding] = []
        deduplicated_count = 0

        for finding in unique_findings:
            if _is_duplicate_against_existing(finding, existing_comments):
                deduplicated_count += 1
                continue
            non_duplicate_findings.append(finding)

        ranked_findings = _sort_findings(non_duplicate_findings)
        kept_findings = ranked_findings[: self._settings.max_comments]
        truncated_findings_count = max(0, len(ranked_findings) - len(kept_findings))

        inline_comments: list[InlineReviewComment] = []
        summary_findings: list[ReviewFinding] = []

        for finding in kept_findings:
            parsed = file_map.get(finding.file_path)
            if parsed is not None and finding.line_number in parsed.valid_right_lines:
                inline_comments.append(
                    InlineReviewComment(
                        path=finding.file_path,
                        line=finding.line_number,
                        side="RIGHT",
                        body=format_inline_comment_body(finding),
                        finding=finding,
                    )
                )
            else:
                summary_findings.append(finding)

        summary_markdown = render_review_markdown(
            chunk_summaries=chunk_summaries,
            inline_comments=inline_comments,
            summary_findings=summary_findings,
            test_gap_report=test_gap_report,
            deduplicated_count=deduplicated_count,
            truncated=truncated,
            degraded=degraded,
            degraded_reasons=degraded_reasons,
            truncated_findings_count=truncated_findings_count,
            max_comments=self._settings.max_comments,
        )

        has_high = any(f.severity == Severity.HIGH for f in kept_findings)
        return ReviewOutput(
            summary_markdown=summary_markdown,
            inline_comments=inline_comments,
            summary_findings=summary_findings,
            findings=kept_findings,
            deduplicated_count=deduplicated_count,
            downgraded_count=len(summary_findings),
            truncated_findings_count=truncated_findings_count,
            test_gap_report=test_gap_report,
            degraded=degraded,
            degraded_reasons=degraded_reasons,
            truncated=truncated,
            has_high_severity=has_high,
        )

    def review_diff_text(self, diff_text: str) -> ReviewOutput:
        """Parse and review a local unified diff string (used by `--dry-run`)."""
        parsed_files = parse_unified_diff(diff_text)
        return self.review_parsed_files(parsed_files)

    def review_pull_request(
        self,
        owner: str,
        repo: str,
        pull_number: int,
        *,
        dry_run: bool = False,
    ) -> ReviewOutput:
        """Fetch PR files & existing comments from GitHub, analyze, and submit one review."""
        if self._github_client is None:
            raise ValueError("GitHubClient is required for pull request review.")

        raw_files = self._github_client.fetch_pull_request_files(owner, repo, pull_number)
        parsed_files = parse_github_files(raw_files)
        existing_comments = self._github_client.fetch_existing_review_comments(
            owner, repo, pull_number
        )
        output = self.review_parsed_files(parsed_files, existing_comments=existing_comments)

        if dry_run:
            return output

        # Avoid noisy posts on PRs that contain only ignored/filtered files (e.g. lockfiles/SVGs).
        if not any(not f.is_ignored and f.patch.strip() for f in parsed_files):
            return output

        def build_422_fallback_body(rejected: Sequence[InlineReviewComment]) -> str:
            return render_review_markdown(
                chunk_summaries=[],
                inline_comments=output.inline_comments,
                summary_findings=output.summary_findings,
                test_gap_report=output.test_gap_report,
                deduplicated_count=output.deduplicated_count,
                truncated=output.truncated,
                degraded=output.degraded,
                degraded_reasons=output.degraded_reasons,
                truncated_findings_count=output.truncated_findings_count,
                max_comments=self._settings.max_comments,
                extra_downgraded_comments=rejected,
            )

        _, fallback_used = self._github_client.submit_review(
            owner,
            repo,
            pull_number,
            body=output.summary_markdown,
            inline_comments=output.inline_comments,
            event="COMMENT",
            fallback_summary_builder=build_422_fallback_body,
        )

        if fallback_used:
            final_markdown = build_422_fallback_body(output.inline_comments)
            return output.model_copy(
                update={
                    "summary_markdown": final_markdown,
                    "inline_comments": [],
                    "summary_findings": _sort_findings(output.findings),
                    "downgraded_count": len(output.findings),
                    "review_submitted": True,
                    "github_422_fallback_used": True,
                }
            )

        return output.model_copy(update={"review_submitted": True})
