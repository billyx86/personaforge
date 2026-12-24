#!/usr/bin/env python3
"""Extract release notes for the pushed tag from CHANGELOG.md."""

import os
import re
import sys
from pathlib import Path

tag = os.environ.get("GITHUB_REF_NAME", "").strip()
version = tag.removeprefix("v")
if not version:
    print("GITHUB_REF_NAME is empty; cannot determine release version.", file=sys.stderr)
    sys.exit(1)

changelog = Path("CHANGELOG.md")
if not changelog.is_file():
    print("CHANGELOG.md not found.", file=sys.stderr)
    sys.exit(1)

header_re = re.compile(rf"^## (\[{re.escape(version)}\]|{re.escape(version)})(?:\s|$)")
date_re = re.compile(r"\s*-\s*\d{4}-\d{2}-\d{2}\s*$")

lines = changelog.read_text(encoding="utf-8").splitlines()
captured: list[str] = []
in_section = False
for line in lines:
    if not in_section:
        if header_re.match(line):
            in_section = True
            captured.append(date_re.sub("", line).rstrip())
    else:
        if line.startswith("## "):
            break
        captured.append(line)

if not in_section:
    print(
        f"Add a ## [{version}] section to CHANGELOG.md before pushing tag {version}",
        file=sys.stderr,
    )
    sys.exit(1)

body_lines = [ln for ln in captured[1:] if ln.strip()]
if not body_lines:
    print(
        f"CHANGELOG.md section ## [{version}] is empty; add release notes before pushing tag {tag}",
        file=sys.stderr,
    )
    sys.exit(1)

notes = "\n".join(captured).strip() + "\n"
Path(os.environ.get("NOTES_FILE", "/tmp/notes.md")).write_text(notes, encoding="utf-8")
