"""Offline CLI tests covering `--dry-run`, `--mock-llm`, `--fail-on-high`, and live flow."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest
import respx

from src.config import Settings
from src.main import main

FIXTURE_DIFF = Path(__file__).parent / "fixtures" / "buggy_pr.diff"


def test_cli_dry_run_with_buggy_fixture_and_mock_llm(
    capsys: pytest.CaptureFixture[str],
) -> None:
    exit_code = main(
        [
            "--dry-run",
            "--diff-file",
            str(FIXTURE_DIFF),
            "--mock-llm",
        ],
        settings=Settings(),
    )
    captured = capsys.readouterr()

    assert exit_code == 0
    assert "=== RENDERED MARKDOWN ===" in captured.out
    assert "=== JSON OUTPUT ===" in captured.out
    assert "<!-- ai-pr-reviewer:v1 -->" in captured.out
    assert "src/orders.py" in captured.out

    json_section = captured.out.split("=== JSON OUTPUT ===", 1)[1].strip()
    payload = json.loads(json_section)
    categories = {item["category"] for item in payload["findings"]}
    assert categories == {"security_gap", "logical_bug", "missing_edge_case_test"}
    assert payload["has_high_severity"] is True
    assert payload["downgraded_count"] == 0
    assert len(payload["inline_comments"]) == 3


def test_cli_dry_run_json_only_and_fail_on_high(
    capsys: pytest.CaptureFixture[str],
) -> None:
    exit_code = main(
        [
            "--dry-run",
            "--diff-file",
            str(FIXTURE_DIFF),
            "--mock-llm",
            "--output-format",
            "json",
            "--fail-on-high",
        ],
        settings=Settings(),
    )
    captured = capsys.readouterr()

    assert exit_code == 1
    payload = json.loads(captured.out)
    assert payload["has_high_severity"] is True


def test_cli_rejects_missing_diff_file(capsys: pytest.CaptureFixture[str]) -> None:
    exit_code = main(
        ["--dry-run", "--diff-file", "does_not_exist.diff", "--mock-llm"],
        settings=Settings(),
    )
    captured = capsys.readouterr()
    assert exit_code == 1
    assert "Diff file not found" in captured.err


@respx.mock
def test_cli_live_mode_offline_with_respx(capsys: pytest.CaptureFixture[str]) -> None:
    respx.get("https://api.github.com/repos/acme/demo/pulls/3/files").mock(
        return_value=httpx.Response(
            200,
            json=[
                {
                    "filename": "src/service.py",
                    "status": "modified",
                    "patch": "@@ -1,1 +1,2 @@\n def run():\n+    return eval(input())",
                }
            ],
        )
    )
    respx.get("https://api.github.com/repos/acme/demo/pulls/3/comments").mock(
        return_value=httpx.Response(200, json=[])
    )
    review_route = respx.post("https://api.github.com/repos/acme/demo/pulls/3/reviews").mock(
        return_value=httpx.Response(200, json={"id": 42})
    )

    settings = Settings(
        github_token="test-github-token",
        github_repository="acme/demo",
        pr_number=3,
        backoff_base_seconds=0.0,
    )
    exit_code = main(["--mock-llm"], settings=settings)
    captured = capsys.readouterr()

    assert exit_code == 0
    assert review_route.call_count == 1
    assert "PR review submitted" in captured.err
