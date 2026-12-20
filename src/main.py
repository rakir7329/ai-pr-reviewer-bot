"""CLI entrypoint supporting live GitHub PR reviews and local `--dry-run` workflows."""

from __future__ import annotations

import argparse
import logging
import sys
from collections.abc import Sequence
from pathlib import Path

from src.config import Settings
from src.github_client import GitHubClient
from src.llm_client import LLMReviewerProtocol, MockLLMClient, OpenAILLMClient
from src.reviewer import PRReviewer
from src.schemas import ReviewOutput


def build_parser() -> argparse.ArgumentParser:
    """Construct CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="ai-pr-reviewer",
        description="Automated AI Pull-Request Reviewer & Test Checker",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run review locally without posting to GitHub and print Markdown/JSON to stdout.",
    )
    parser.add_argument(
        "--diff-file",
        type=Path,
        default=None,
        help="Path to a local unified diff file (offline review when combined with --dry-run).",
    )
    parser.add_argument(
        "--mock-llm",
        action="store_true",
        help="Use deterministic offline mock LLM analyzer instead of calling LLM_BASE_URL.",
    )
    parser.add_argument(
        "--repo",
        type=str,
        default=None,
        help="GitHub repository in 'owner/repo' format (overrides GITHUB_REPOSITORY).",
    )
    parser.add_argument(
        "--pr",
        type=int,
        default=None,
        help="Pull request number (overrides PR_NUMBER).",
    )
    parser.add_argument(
        "--fail-on-high",
        action="store_true",
        help="Exit non-zero if any high-severity finding is detected or strict review degrades.",
    )
    parser.add_argument(
        "--output-format",
        choices=("both", "markdown", "json"),
        default="both",
        help="Stdout format in --dry-run mode (default: both).",
    )
    return parser


def _render_stdout(output: ReviewOutput, output_format: str) -> str:
    if output_format == "json":
        return output.model_dump_json(indent=2)
    if output_format == "markdown":
        return output.summary_markdown

    sections: list[str] = [
        "=== RENDERED MARKDOWN ===",
        output.summary_markdown,
    ]
    if output.inline_comments:
        sections.extend(["", "=== INLINE COMMENTS ==="])
        for comment in output.inline_comments:
            sections.append(f"[{comment.path}:{comment.line} ({comment.side})]")
            sections.append(comment.body)
            sections.append("")
    sections.extend(
        [
            "=== JSON OUTPUT ===",
            output.model_dump_json(indent=2),
        ]
    )
    return "\n".join(sections)


def _create_llm_client(settings: Settings, *, mock_llm: bool) -> LLMReviewerProtocol:
    if mock_llm:
        return MockLLMClient()
    return OpenAILLMClient(settings)


def main(argv: Sequence[str] | None = None, *, settings: Settings | None = None) -> int:
    """CLI main function returning an OS exit code."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(levelname)s %(name)s: %(message)s",
        stream=sys.stderr,
    )
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    active_settings = settings or Settings()

    fail_on_high = bool(args.fail_on_high or active_settings.fail_on_high)

    try:
        llm_client = _create_llm_client(active_settings, mock_llm=args.mock_llm)
    except ValueError as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 1

    try:
        if args.diff_file is not None:
            if not args.dry_run:
                print(
                    "Error: --diff-file is intended for local --dry-run inspection.",
                    file=sys.stderr,
                )
                return 1
            if not args.diff_file.is_file():
                print(f"Error: Diff file not found: {args.diff_file}", file=sys.stderr)
                return 1
            diff_text = args.diff_file.read_text(encoding="utf-8")
            reviewer = PRReviewer(active_settings, llm_client=llm_client)
            output = reviewer.review_diff_text(diff_text)
        else:
            pr_number = args.pr if args.pr is not None else active_settings.pr_number
            if pr_number is None:
                print(
                    "Error: Pull request number is required via --pr or PR_NUMBER "
                    "(or pass --dry-run --diff-file <path>).",
                    file=sys.stderr,
                )
                return 1
            owner, repo = active_settings.parsed_repository(args.repo)
            with GitHubClient(active_settings) as gh_client:
                reviewer = PRReviewer(
                    active_settings,
                    llm_client=llm_client,
                    github_client=gh_client,
                )
                output = reviewer.review_pull_request(
                    owner,
                    repo,
                    pr_number,
                    dry_run=args.dry_run,
                )
    except Exception as exc:
        print(f"Error executing PR review: {exc}", file=sys.stderr)
        return 1
    finally:
        close_fn = getattr(llm_client, "close", None)
        if callable(close_fn):
            close_fn()

    if args.dry_run:
        print(_render_stdout(output, args.output_format))
    else:
        status = "submitted" if output.review_submitted else "skipped (no reviewable changes)"
        print(
            f"PR review {status}: {len(output.findings)} finding(s), "
            f"{len(output.inline_comments)} inline, {len(output.summary_findings)} summary-only.",
            file=sys.stderr,
        )

    if fail_on_high and (output.has_high_severity or output.degraded):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
