"""Unit tests for unified diff parsing, filtering, test-gap checks, and chunking."""

from __future__ import annotations

from src.diff_parser import (
    annotate_patch_with_right_lines,
    build_diff_chunks,
    detect_test_gaps,
    extract_valid_right_lines,
    parse_github_files,
    parse_hunk_header,
    parse_unified_diff,
    should_ignore_file,
)


def test_should_ignore_noisy_and_deleted_files() -> None:
    assert should_ignore_file("package-lock.json") == (True, "lockfile")
    assert should_ignore_file("poetry.lock") == (True, "lockfile")
    assert should_ignore_file("static/app.min.js") == (True, "minified or generated bundle")
    assert should_ignore_file("assets/logo.svg") == (True, "svg or binary asset")
    assert should_ignore_file("src/legacy.py", status="deleted") == (True, "deleted file")
    assert should_ignore_file("src/blob.dat", is_binary=True) == (True, "binary file")
    assert should_ignore_file("src/service.py", status="modified") == (False, None)


def test_parse_hunk_header_handles_omitted_counts_and_malformed() -> None:
    assert parse_hunk_header("@@ -10,4 +12,7 @@ def foo():") == (10, 4, 12, 7)
    assert parse_hunk_header("@@ -1 +1 @@") == (1, 1, 1, 1)
    assert parse_hunk_header("@@ -0,0 +1,5 @@") == (0, 0, 1, 5)
    assert parse_hunk_header("@@ invalid header @@") is None


def test_extract_valid_right_lines_excludes_deletions_and_no_newline() -> None:
    patch = (
        "@@ -5,3 +5,4 @@\n"
        " keep_five = 5\n"
        "-old_six = 6\n"
        "+new_six = 6\n"
        "+new_seven = 7\n"
        " keep_eight = 8\n"
        "\\ No newline at end of file"
    )
    hunks, valid = extract_valid_right_lines(patch)
    assert len(hunks) == 1
    assert valid == {5, 6, 7, 8}


def test_parse_unified_diff_tolerates_malformed_hunks_and_mixed_files() -> None:
    malformed_diff = (
        "diff --git a/package-lock.json b/package-lock.json\n"
        "--- a/package-lock.json\n"
        "+++ b/package-lock.json\n"
        "@@ -1,2 +1,2 @@\n"
        "-  \"version\": \"1.0.0\"\n"
        "+  \"version\": \"1.0.1\"\n"
        "diff --git a/assets/icon.svg b/assets/icon.svg\n"
        "new file mode 100644\n"
        "--- /dev/null\n"
        "+++ b/assets/icon.svg\n"
        "@@ -0,0 +1,1 @@\n"
        "+<svg/>\n"
        "diff --git a/src/removed.py b/src/removed.py\n"
        "deleted file mode 100644\n"
        "--- a/src/removed.py\n"
        "+++ /dev/null\n"
        "@@ -1,2 +0,0 @@\n"
        "-x = 1\n"
        "-y = 2\n"
        "diff --git a/src/calc.py b/src/calc.py\n"
        "--- a/src/calc.py\n"
        "+++ b/src/calc.py\n"
        "@@ -corrupted +header @@\n"
        "unexpected garbage line\n"
        "@@ -10,2 +10,3 @@\n"
        " a = 1\n"
        "+b = 2\n"
        " c = 3\n"
    )
    parsed = parse_unified_diff(malformed_diff)
    by_path = {f.path: f for f in parsed}

    assert by_path["package-lock.json"].is_ignored is True
    assert by_path["assets/icon.svg"].is_ignored is True
    assert by_path["src/removed.py"].is_ignored is True
    assert by_path["src/removed.py"].status == "deleted"

    calc = by_path["src/calc.py"]
    assert calc.is_ignored is False
    assert calc.valid_right_lines == {10, 11, 12}


def test_parse_github_files_handles_removed_and_missing_patch() -> None:
    raw = [
        {
            "filename": "src/app.py",
            "status": "modified",
            "patch": "@@ -1,1 +1,2 @@\n x = 1\n+y = 2",
        },
        {
            "filename": "src/old.py",
            "status": "removed",
            "patch": "@@ -1,1 +0,0 @@\n-old = 1",
        },
        {
            "filename": "src/huge_generated.py",
            "status": "modified",
            "patch": None,
        },
        {
            "filename": "vendor/huge.bin",
            "status": "modified",
            "patch": None,
        },
    ]
    parsed = parse_github_files(raw)
    assert len(parsed) == 4
    assert parsed[0].valid_right_lines == {1, 2}
    assert parsed[1].status == "deleted"
    assert parsed[1].is_ignored is True
    assert parsed[2].is_ignored is True
    assert parsed[2].ignore_reason == "missing patch (binary or oversized file)"
    assert parsed[3].is_ignored is True
    assert parsed[3].ignore_reason == "svg or binary asset"


def test_detect_test_gaps_matches_and_flags_src_files() -> None:
    diff_text = (
        "diff --git a/src/auth.py b/src/auth.py\n"
        "--- a/src/auth.py\n"
        "+++ b/src/auth.py\n"
        "@@ -1,1 +1,2 @@\n"
        " x = 1\n"
        "+y = 2\n"
        "diff --git a/src/billing/invoice.py b/src/billing/invoice.py\n"
        "--- a/src/billing/invoice.py\n"
        "+++ b/src/billing/invoice.py\n"
        "@@ -1,1 +1,2 @@\n"
        " a = 1\n"
        "+b = 2\n"
        "diff --git a/tests/test_auth.py b/tests/test_auth.py\n"
        "--- a/tests/test_auth.py\n"
        "+++ b/tests/test_auth.py\n"
        "@@ -1,1 +1,2 @@\n"
        " assert True\n"
        "+assert 1 == 1\n"
    )
    parsed = parse_unified_diff(diff_text)
    report = detect_test_gaps(parsed)

    assert report.modified_source_files == ["src/auth.py", "src/billing/invoice.py"]
    assert report.modified_test_files == ["tests/test_auth.py"]
    assert report.matched_tests == {"src/auth.py": ["tests/test_auth.py"]}
    assert report.untested_source_files == ["src/billing/invoice.py"]


def test_detect_test_gaps_skips_init_and_matches_nested_flattened_test() -> None:
    diff_text = (
        "diff --git a/src/__init__.py b/src/__init__.py\n"
        "--- a/src/__init__.py\n"
        "+++ b/src/__init__.py\n"
        "@@ -0,0 +1 @@\n"
        "+__version__ = '0.1.0'\n"
        "diff --git a/src/api/client.py b/src/api/client.py\n"
        "--- a/src/api/client.py\n"
        "+++ b/src/api/client.py\n"
        "@@ -1,1 +1,2 @@\n"
        " pass\n"
        "+x = 1\n"
        "diff --git a/tests/test_api_client.py b/tests/test_api_client.py\n"
        "--- a/tests/test_api_client.py\n"
        "+++ b/tests/test_api_client.py\n"
        "@@ -1,1 +1,2 @@\n"
        " pass\n"
        "+assert True\n"
    )
    report = detect_test_gaps(parse_unified_diff(diff_text))
    assert report.modified_source_files == ["src/api/client.py"]
    assert report.untested_source_files == []
    assert report.matched_tests == {"src/api/client.py": ["tests/test_api_client.py"]}


def test_build_diff_chunks_enforces_chunk_and_global_budgets() -> None:
    long_lines = "\n".join(f"+value_{i} = {i}" for i in range(1, 60))
    diff_text = (
        "diff --git a/src/a.py b/src/a.py\n"
        "--- a/src/a.py\n"
        "+++ b/src/a.py\n"
        "@@ -0,0 +1,59 @@\n"
        f"{long_lines}\n"
        "diff --git a/src/b.py b/src/b.py\n"
        "--- a/src/b.py\n"
        "+++ b/src/b.py\n"
        "@@ -0,0 +1,59 @@\n"
        f"{long_lines}\n"
    )
    parsed = parse_unified_diff(diff_text)
    chunks, truncated = build_diff_chunks(parsed, max_diff_chars=900, chunk_char_budget=500)

    assert truncated is True
    assert len(chunks) >= 1
    assert all(chunk.char_count <= 500 for chunk in chunks)
    annotated = annotate_patch_with_right_lines(parsed[0].patch)
    assert "[R1] +value_1 = 1" in annotated
