"""Hermetic subprocess tests for scripts/extract_release_notes.py."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPT_PATH = REPO_ROOT / "scripts" / "extract_release_notes.py"


def _run_extractor(
    cwd: Path,
    *,
    github_ref_name: str,
    notes_file: Path,
) -> subprocess.CompletedProcess[str]:
    env = dict(os.environ)
    env["GITHUB_REF_NAME"] = github_ref_name
    env["NOTES_FILE"] = str(notes_file)
    return subprocess.run(
        [sys.executable, str(SCRIPT_PATH)],
        cwd=cwd,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )


def test_extract_release_notes_success(tmp_path: Path) -> None:
    """Matching dated section writes release notes with stripped date and exits 0."""
    changelog = tmp_path / "CHANGELOG.md"
    changelog.write_text(
        "# Changelog\n\n"
        "## [Unreleased]\n\n"
        "## [0.1.0] - 2026-12-24\n\n"
        "### Added\n\n"
        "- Initial release.\n\n"
        "## [0.0.1] - 2026-11-01\n\n"
        "- Earlier prototype.\n",
        encoding="utf-8",
    )
    notes_file = tmp_path / "notes.md"

    proc = _run_extractor(tmp_path, github_ref_name="v0.1.0", notes_file=notes_file)

    assert proc.returncode == 0, proc.stderr
    assert notes_file.is_file()
    content = notes_file.read_text(encoding="utf-8")
    assert content.startswith("## [0.1.0]\n")
    assert "2026-12-24" not in content
    assert "- Initial release." in content
    assert "Earlier prototype" not in content


def test_extract_release_notes_missing_section(tmp_path: Path) -> None:
    """Missing target version section exits 1 with guidance message."""
    (tmp_path / "CHANGELOG.md").write_text(
        "# Changelog\n\n## [Unreleased]\n\n- Pending work.\n",
        encoding="utf-8",
    )
    notes_file = tmp_path / "notes.md"

    proc = _run_extractor(tmp_path, github_ref_name="v0.1.0", notes_file=notes_file)

    assert proc.returncode == 1
    assert "Add a ## [0.1.0] section" in proc.stderr
    assert not notes_file.exists()


def test_extract_release_notes_empty_section(tmp_path: Path) -> None:
    """Section header followed only by whitespace/blank lines exits 1."""
    (tmp_path / "CHANGELOG.md").write_text(
        "# Changelog\n\n## [0.1.0] - 2026-12-24\n\n   \n\n## [0.0.1] - 2026-11-01\n\n- Old.\n",
        encoding="utf-8",
    )
    notes_file = tmp_path / "notes.md"

    proc = _run_extractor(tmp_path, github_ref_name="v0.1.0", notes_file=notes_file)

    assert proc.returncode == 1
    assert "is empty" in proc.stderr
    assert not notes_file.exists()


def test_extract_release_notes_empty_ref_name(tmp_path: Path) -> None:
    """Empty GITHUB_REF_NAME exits 1 without touching notes file."""
    (tmp_path / "CHANGELOG.md").write_text(
        "# Changelog\n\n## [0.1.0] - 2026-12-24\n\n- Initial release.\n",
        encoding="utf-8",
    )
    notes_file = tmp_path / "notes.md"

    proc = _run_extractor(tmp_path, github_ref_name="", notes_file=notes_file)

    assert proc.returncode == 1
    assert "GITHUB_REF_NAME is empty" in proc.stderr
    assert not notes_file.exists()


def test_extract_release_notes_missing_changelog(tmp_path: Path) -> None:
    """Missing CHANGELOG.md in working directory exits 1."""
    notes_file = tmp_path / "notes.md"

    proc = _run_extractor(tmp_path, github_ref_name="v0.1.0", notes_file=notes_file)

    assert proc.returncode == 1
    assert "CHANGELOG.md not found." in proc.stderr
    assert not notes_file.exists()
