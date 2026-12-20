"""Pure functions for unified diff parsing, filtering, test-gap checks, and chunking."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from pathlib import PurePosixPath
from typing import Any, Literal

from src.schemas import DiffChunk, DiffHunk, ParsedFileDiff, TestGapReport

_HUNK_HEADER_RE = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")
_DIFF_GIT_RE = re.compile(r'^diff --git "?a/(.+?)"? "?b/(.+?)"?$')

_LOCKFILE_NAMES: frozenset[str] = frozenset(
    {
        "package-lock.json",
        "yarn.lock",
        "pnpm-lock.yaml",
        "poetry.lock",
        "pipfile.lock",
        "uv.lock",
        "cargo.lock",
        "gemfile.lock",
        "composer.lock",
        "go.sum",
        "flake.lock",
        "mix.lock",
        "pdm.lock",
        "bun.lock",
        "bun.lockb",
    }
)

_MINIFIED_SUFFIXES: tuple[str, ...] = (
    ".min.js",
    ".min.mjs",
    ".min.css",
    ".bundle.js",
    ".bundle.css",
    ".chunk.js",
    ".chunk.css",
    ".js.map",
    ".css.map",
    ".map",
)

_BINARY_OR_ASSET_SUFFIXES: frozenset[str] = frozenset(
    {
        ".svg",
        ".png",
        ".jpg",
        ".jpeg",
        ".gif",
        ".webp",
        ".ico",
        ".bmp",
        ".tiff",
        ".pdf",
        ".woff",
        ".woff2",
        ".ttf",
        ".eot",
        ".otf",
        ".mp3",
        ".mp4",
        ".wav",
        ".zip",
        ".tar",
        ".gz",
        ".tgz",
        ".bz2",
        ".xz",
        ".7z",
        ".pyc",
        ".pyo",
        ".exe",
        ".dll",
        ".so",
        ".dylib",
        ".bin",
        ".wasm",
    }
)

_IGNORED_DIR_PARTS: frozenset[str] = frozenset({"node_modules", "__pycache__", ".venv", "venv"})


def normalize_diff_path(raw_path: str) -> str:
    """Normalize a diff path to repo-relative POSIX form."""
    cleaned = raw_path.strip().strip('"').replace("\\", "/")
    if cleaned.startswith(("a/", "b/")):
        cleaned = cleaned[2:]
    while cleaned.startswith("./"):
        cleaned = cleaned[2:]
    return cleaned


def should_ignore_file(
    path: str,
    status: str = "modified",
    is_binary: bool = False,
) -> tuple[bool, str | None]:
    """Determine whether a changed file should be excluded from AI diff review."""
    normalized_status = status.lower()
    if normalized_status in {"deleted", "removed"}:
        return True, "deleted file"
    if is_binary:
        return True, "binary file"

    normalized_path = normalize_diff_path(path)
    posix_path = PurePosixPath(normalized_path)
    lower_name = posix_path.name.lower()

    if any(part in _IGNORED_DIR_PARTS for part in posix_path.parts):
        return True, "vendored or cache directory"
    if lower_name in _LOCKFILE_NAMES or lower_name.endswith(".lock"):
        return True, "lockfile"
    if lower_name.endswith(_MINIFIED_SUFFIXES):
        return True, "minified or generated bundle"
    if posix_path.suffix.lower() in _BINARY_OR_ASSET_SUFFIXES:
        return True, "svg or binary asset"

    return False, None


def parse_hunk_header(line: str) -> tuple[int, int, int, int] | None:
    """Parse a unified diff hunk header `@@ -a,b +c,d @@`."""
    match = _HUNK_HEADER_RE.match(line.strip())
    if not match:
        return None
    old_start = int(match.group(1))
    old_count = int(match.group(2)) if match.group(2) is not None else 1
    new_start = int(match.group(3))
    new_count = int(match.group(4)) if match.group(4) is not None else 1
    return old_start, old_count, new_start, new_count


def extract_valid_right_lines(patch: str) -> tuple[list[DiffHunk], set[int]]:
    """Parse unified diff hunks and extract exact valid right-side line numbers.

    GitHub Pull Request review comments on `side="RIGHT"` are valid only for added (`+`)
    and context (` `) lines appearing inside a `@@ ... @@` hunk. Malformed hunk headers
    or stray non-diff lines are tolerated gracefully without raising.
    """
    if not patch or not patch.strip():
        return [], set()

    hunks: list[DiffHunk] = []
    all_valid_lines: set[int] = set()

    current_hunk: DiffHunk | None = None
    right_line = 0
    old_remaining = 0
    new_remaining = 0

    for raw_line in patch.splitlines():
        if raw_line.startswith("@@"):
            parsed_header = parse_hunk_header(raw_line)
            if current_hunk is not None:
                hunks.append(current_hunk)
                current_hunk = None
            if parsed_header is None:
                continue
            old_start, old_count, new_start, new_count = parsed_header
            current_hunk = DiffHunk(
                old_start=old_start,
                old_count=old_count,
                new_start=new_start,
                new_count=new_count,
                header=raw_line,
            )
            right_line = new_start
            old_remaining = old_count
            new_remaining = new_count
            continue

        if current_hunk is None:
            continue

        if raw_line.startswith("\\"):
            current_hunk.lines.append(raw_line)
            continue

        if raw_line.startswith("+") and not raw_line.startswith("+++"):
            current_hunk.lines.append(raw_line)
            if right_line >= 1:
                current_hunk.valid_right_lines.add(right_line)
                all_valid_lines.add(right_line)
            right_line += 1
            new_remaining = max(0, new_remaining - 1)
            continue

        if raw_line.startswith("-") and not raw_line.startswith("---"):
            current_hunk.lines.append(raw_line)
            old_remaining = max(0, old_remaining - 1)
            continue

        if raw_line.startswith(" "):
            current_hunk.lines.append(raw_line)
            if right_line >= 1:
                current_hunk.valid_right_lines.add(right_line)
                all_valid_lines.add(right_line)
            right_line += 1
            old_remaining = max(0, old_remaining - 1)
            new_remaining = max(0, new_remaining - 1)
            continue

        if raw_line == "" and old_remaining > 0 and new_remaining > 0:
            # Handle blank context lines where trailing single space was stripped.
            current_hunk.lines.append(" ")
            if right_line >= 1:
                current_hunk.valid_right_lines.add(right_line)
                all_valid_lines.add(right_line)
            right_line += 1
            old_remaining -= 1
            new_remaining -= 1

    if current_hunk is not None:
        hunks.append(current_hunk)

    return hunks, all_valid_lines


def _finalize_file_diff(
    *,
    path: str,
    old_path: str | None,
    status: Literal["added", "modified", "renamed", "deleted"],
    is_binary: bool,
    patch_lines: list[str],
    missing_patch: bool = False,
) -> ParsedFileDiff:
    patch = "\n".join(patch_lines)
    ignored, reason = should_ignore_file(path, status=status, is_binary=is_binary)
    if not ignored and missing_patch:
        ignored = True
        reason = "missing patch (binary or oversized file)"

    hunks: list[DiffHunk] = []
    valid_right_lines: set[int] = set()
    if not ignored and patch:
        hunks, valid_right_lines = extract_valid_right_lines(patch)

    return ParsedFileDiff(
        path=path,
        old_path=old_path,
        status=status,
        is_binary=is_binary,
        is_ignored=ignored,
        ignore_reason=reason,
        patch=patch,
        hunks=hunks,
        valid_right_lines=valid_right_lines,
        char_count=len(patch),
    )


def parse_unified_diff(diff_text: str) -> list[ParsedFileDiff]:
    """Parse a full unified diff string (e.g., `git diff` output) into file models."""
    if not diff_text or not diff_text.strip():
        return []

    parsed_files: list[ParsedFileDiff] = []
    lines = diff_text.splitlines()

    cur_old_path: str | None = None
    cur_new_path: str | None = None
    cur_status: Literal["added", "modified", "renamed", "deleted"] = "modified"
    cur_binary = False
    cur_patch_lines: list[str] = []
    in_file = False
    in_hunk = False

    def flush_current() -> None:
        nonlocal in_file, cur_old_path, cur_new_path, cur_status, cur_binary, cur_patch_lines
        nonlocal in_hunk
        if not in_file:
            return
        resolved_path = cur_new_path or cur_old_path or ""
        if resolved_path and resolved_path != "/dev/null":
            parsed_files.append(
                _finalize_file_diff(
                    path=resolved_path,
                    old_path=cur_old_path if cur_old_path != resolved_path else None,
                    status=cur_status,
                    is_binary=cur_binary,
                    patch_lines=cur_patch_lines,
                )
            )
        elif cur_old_path and cur_status == "deleted":
            parsed_files.append(
                _finalize_file_diff(
                    path=cur_old_path,
                    old_path=None,
                    status="deleted",
                    is_binary=cur_binary,
                    patch_lines=cur_patch_lines,
                )
            )
        in_file = False
        in_hunk = False
        cur_old_path = None
        cur_new_path = None
        cur_status = "modified"
        cur_binary = False
        cur_patch_lines = []

    idx = 0
    while idx < len(lines):
        line = lines[idx]

        git_match = _DIFF_GIT_RE.match(line)
        if git_match:
            flush_current()
            in_file = True
            cur_old_path = normalize_diff_path(git_match.group(1))
            cur_new_path = normalize_diff_path(git_match.group(2))
            idx += 1
            continue

        # Support unified diffs that start directly with `--- a/foo` without `diff --git`.
        if (
            not in_hunk
            and line.startswith("--- ")
            and idx + 1 < len(lines)
            and lines[idx + 1].startswith("+++ ")
        ):
            if not in_file:
                in_file = True
            old_raw = line[4:].strip()
            new_raw = lines[idx + 1][4:].strip()
            if old_raw == "/dev/null":
                cur_status = "added"
                cur_old_path = None
            else:
                cur_old_path = normalize_diff_path(old_raw)

            if new_raw == "/dev/null":
                cur_status = "deleted"
                cur_new_path = None
            else:
                cur_new_path = normalize_diff_path(new_raw)
            idx += 2
            continue

        if not in_file:
            idx += 1
            continue

        if not in_hunk:
            if line.startswith("deleted file mode"):
                cur_status = "deleted"
                idx += 1
                continue
            if line.startswith("new file mode"):
                cur_status = "added"
                idx += 1
                continue
            if line.startswith("rename from "):
                cur_status = "renamed"
                cur_old_path = normalize_diff_path(line[len("rename from ") :])
                idx += 1
                continue
            if line.startswith("rename to "):
                cur_status = "renamed"
                cur_new_path = normalize_diff_path(line[len("rename to ") :])
                idx += 1
                continue
            if line.startswith("GIT binary patch") or (
                line.startswith("Binary files ") and line.endswith(" differ")
            ):
                cur_binary = True
                idx += 1
                continue

        if line.startswith("@@"):
            in_hunk = True
            cur_patch_lines.append(line)
            idx += 1
            continue

        if in_hunk:
            cur_patch_lines.append(line)

        idx += 1

    flush_current()
    return parsed_files


def parse_github_files(raw_files: Sequence[Mapping[str, Any]]) -> list[ParsedFileDiff]:
    """Convert raw GitHub `/pulls/{n}/files` payload items into `ParsedFileDiff` models."""
    parsed_files: list[ParsedFileDiff] = []
    for item in raw_files:
        filename = normalize_diff_path(str(item.get("filename", "")))
        if not filename:
            continue

        raw_status = str(item.get("status", "modified")).lower()
        status_map: dict[str, Literal["added", "modified", "renamed", "deleted"]] = {
            "added": "added",
            "removed": "deleted",
            "deleted": "deleted",
            "renamed": "renamed",
            "modified": "modified",
            "copied": "added",
            "changed": "modified",
        }
        status = status_map.get(raw_status, "modified")
        previous = item.get("previous_filename")
        old_path = normalize_diff_path(str(previous)) if previous else None
        patch = item.get("patch")
        missing_patch = patch is None
        patch_text = str(patch) if patch is not None else ""

        parsed_files.append(
            _finalize_file_diff(
                path=filename,
                old_path=old_path,
                status=status,
                is_binary=False,
                patch_lines=patch_text.splitlines(),
                missing_patch=missing_patch,
            )
        )
    return parsed_files


def _test_matches_source(source_path: str, test_path: str) -> bool:
    """Return True if a modified test file reasonably corresponds to a `src/` file."""
    src_posix = PurePosixPath(source_path)
    test_posix = PurePosixPath(test_path)

    src_stem = src_posix.stem.lower()
    test_stem = test_posix.stem.lower()

    if test_stem in {f"test_{src_stem}", f"{src_stem}_test"}:
        return True
    if test_stem.startswith(f"test_{src_stem}_") or test_stem.endswith(f"_{src_stem}_test"):
        return True

    rel_parts = [part.lower() for part in src_posix.parts[1:]]
    if len(rel_parts) > 1:
        flattened = "_".join([*rel_parts[:-1], src_stem])
        if test_stem in {f"test_{flattened}", f"{flattened}_test"} or test_stem.startswith(
            f"test_{flattened}_"
        ):
            return True

    return False


def detect_test_gaps(files: Sequence[ParsedFileDiff]) -> TestGapReport:
    """Flag modified `src/` files lacking matching updates under `tests/`."""
    modified_sources: list[str] = []
    modified_tests: list[str] = []

    for file_diff in files:
        if file_diff.status == "deleted" or file_diff.is_ignored:
            continue
        posix = PurePosixPath(file_diff.path)
        parts = posix.parts
        if not parts:
            continue
        top_dir = parts[0].lower()
        if top_dir == "src":
            if posix.name == "__init__.py":
                continue
            modified_sources.append(file_diff.path)
        elif top_dir == "tests":
            modified_tests.append(file_diff.path)

    matched_tests: dict[str, list[str]] = {}
    untested_sources: list[str] = []

    for src_path in modified_sources:
        matches = [
            test_path
            for test_path in modified_tests
            if _test_matches_source(src_path, test_path)
        ]
        if matches:
            matched_tests[src_path] = matches
        else:
            untested_sources.append(src_path)

    return TestGapReport(
        modified_source_files=modified_sources,
        modified_test_files=modified_tests,
        untested_source_files=untested_sources,
        matched_tests=matched_tests,
    )


def annotate_patch_with_right_lines(patch: str) -> str:
    """Annotate patch lines with exact right-side line numbers for LLM accuracy."""
    if not patch:
        return ""

    annotated: list[str] = []
    right_line = 0
    old_remaining = 0
    new_remaining = 0
    in_hunk = False

    for raw_line in patch.splitlines():
        if raw_line.startswith("@@"):
            parsed = parse_hunk_header(raw_line)
            annotated.append(raw_line)
            if parsed is not None:
                _, old_count, new_start, new_count = parsed
                right_line = new_start
                old_remaining = old_count
                new_remaining = new_count
                in_hunk = True
            else:
                in_hunk = False
            continue

        if not in_hunk:
            annotated.append(raw_line)
            continue

        if raw_line.startswith("\\"):
            annotated.append(raw_line)
        elif raw_line.startswith("+") and not raw_line.startswith("+++"):
            annotated.append(f"[R{right_line}] {raw_line}")
            right_line += 1
            new_remaining = max(0, new_remaining - 1)
        elif raw_line.startswith("-") and not raw_line.startswith("---"):
            annotated.append(f"[DEL] {raw_line}")
            old_remaining = max(0, old_remaining - 1)
        elif raw_line.startswith(" "):
            annotated.append(f"[R{right_line}] {raw_line}")
            right_line += 1
            old_remaining = max(0, old_remaining - 1)
            new_remaining = max(0, new_remaining - 1)
        elif raw_line == "" and old_remaining > 0 and new_remaining > 0:
            annotated.append(f"[R{right_line}]  ")
            right_line += 1
            old_remaining -= 1
            new_remaining -= 1

    return "\n".join(annotated)


def _format_file_section(file_diff: ParsedFileDiff, body_text: str) -> str:
    header = f"### File: {file_diff.path} (status: {file_diff.status})"
    return f"{header}\n{body_text}".strip()


def _split_annotated_hunks(file_diff: ParsedFileDiff, chunk_budget: int) -> list[str]:
    """Split an oversized file patch along hunk boundaries or truncate safely."""
    annotated_full = annotate_patch_with_right_lines(file_diff.patch)
    full_section = _format_file_section(file_diff, annotated_full)
    if len(full_section) <= chunk_budget:
        return [full_section]

    hunks_text: list[str] = []
    if file_diff.hunks:
        for hunk in file_diff.hunks:
            raw_hunk = "\n".join([hunk.header, *hunk.lines])
            hunks_text.append(annotate_patch_with_right_lines(raw_hunk))
    else:
        hunks_text.append(annotated_full)

    sections: list[str] = []
    current_parts: list[str] = []
    header = f"### File: {file_diff.path} (status: {file_diff.status})"

    for hunk_block in hunks_text:
        candidate_body = "\n".join([*current_parts, hunk_block]) if current_parts else hunk_block
        candidate = f"{header}\n{candidate_body}"
        if len(candidate) <= chunk_budget:
            current_parts.append(hunk_block)
            continue

        if current_parts:
            sections.append(f"{header}\n" + "\n".join(current_parts))
            current_parts = []

        single_candidate = f"{header}\n{hunk_block}"
        if len(single_candidate) <= chunk_budget:
            current_parts = [hunk_block]
        else:
            marker = "\n... [truncated due to character budget]"
            allowed = max(100, chunk_budget - len(header) - len(marker) - 1)
            sections.append(f"{header}\n{hunk_block[:allowed]}{marker}")

    if current_parts:
        sections.append(f"{header}\n" + "\n".join(current_parts))

    return sections


def build_diff_chunks(
    files: Sequence[ParsedFileDiff],
    max_diff_chars: int,
    chunk_char_budget: int,
) -> tuple[list[DiffChunk], bool]:
    """Group reviewable files into character-budgeted chunks, enforcing `max_diff_chars`."""
    reviewable = [f for f in files if not f.is_ignored and f.patch.strip()]
    if not reviewable:
        return [], False

    effective_chunk_budget = max(200, min(chunk_char_budget, max_diff_chars))

    raw_chunks: list[tuple[list[ParsedFileDiff], str, bool]] = []
    current_files: list[ParsedFileDiff] = []
    current_sections: list[str] = []
    total_chars_used = 0
    was_truncated = False

    def flush_chunk() -> None:
        nonlocal current_files, current_sections
        if not current_sections:
            return
        text = "\n\n".join(current_sections)
        raw_chunks.append((list(current_files), text, False))
        current_files = []
        current_sections = []

    for file_diff in reviewable:
        remaining_global = max_diff_chars - total_chars_used
        if remaining_global <= 80:
            was_truncated = True
            break

        file_sections = _split_annotated_hunks(file_diff, effective_chunk_budget)
        for section in file_sections:
            remaining_global = max_diff_chars - total_chars_used
            if remaining_global <= 80:
                was_truncated = True
                break

            section_to_add = section
            section_truncated = False
            if len(section_to_add) > remaining_global:
                marker = "\n... [truncated due to global diff character budget]"
                allowed = max(50, remaining_global - len(marker))
                section_to_add = f"{section_to_add[:allowed]}{marker}"
                section_truncated = True
                was_truncated = True

            current_len = sum(len(s) for s in current_sections) + 2 * len(current_sections)
            if current_sections and current_len + len(section_to_add) + 2 > effective_chunk_budget:
                flush_chunk()

            current_sections.append(section_to_add)
            if file_diff not in current_files:
                current_files.append(file_diff)
            total_chars_used += len(section_to_add)

            if section_truncated:
                flush_chunk()
                break

        if was_truncated and max_diff_chars - total_chars_used <= 80:
            break

    flush_chunk()

    total_chunks = len(raw_chunks)
    chunks = [
        DiffChunk(
            chunk_index=index,
            total_chunks=total_chunks,
            files=chunk_files,
            diff_text=text,
            char_count=len(text),
            truncated=was_truncated and index == total_chunks,
        )
        for index, (chunk_files, text, _) in enumerate(raw_chunks, start=1)
    ]
    return chunks, was_truncated
