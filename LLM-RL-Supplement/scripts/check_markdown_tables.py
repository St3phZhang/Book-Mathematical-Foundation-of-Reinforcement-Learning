#!/usr/bin/env python3
"""Check GFM table cell counts in both canonical editions.

Unescaped pipes divide cells even inside inline mathematics/code. A renderer may
silently drop surplus cells, so mathematical compilation alone is insufficient.
This check reports table structure; it is not a visual-layout or math proof.
"""
from __future__ import annotations
import argparse
import json
import re
from pathlib import Path


def cells(line: str) -> list[str]:
    parts = re.split(r"(?<!\\)\|", line.strip())
    if parts and not parts[0].strip():
        parts.pop(0)
    if parts and not parts[-1].strip():
        parts.pop()
    return parts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    files, errors = [], []
    for lang in ("en", "cn"):
        paths = [root / lang / "README.md", *sorted((root / lang / "chapters").glob("*.md")),
                 *sorted((root / lang / "appendices").glob("*.md"))]
        for path in paths:
            lines = path.read_text().splitlines()
            tables = []
            fence = None
            columns = None
            for i, line in enumerate(lines):
                marker = re.match(r"^\s*(`{3,}|~{3,})", line)
                if marker:
                    char = marker[1][0]
                    fence = None if fence == char else char
                    columns = None
                    continue
                if fence:
                    continue
                if i and "|" in line and all(re.fullmatch(r"\s*:?-{3,}:?\s*", c) for c in cells(line)):
                    columns = len(cells(lines[i - 1]))
                    if len(cells(line)) != columns:
                        errors.append({"file": str(path.relative_to(root)), "line": i + 1,
                                       "issue": "header/separator cell-count mismatch"})
                    tables.append({"line": i, "columns": columns, "body_rows": 0})
                    continue
                if columns is not None:
                    if "|" not in line or not line.strip():
                        columns = None
                    else:
                        actual = len(cells(line))
                        tables[-1]["body_rows"] += 1
                        if actual != columns:
                            errors.append({"file": str(path.relative_to(root)), "line": i + 1,
                                           "expected_cells": columns, "actual_cells": actual})
            files.append({"file": str(path.relative_to(root)), "tables": tables})
    report = {"scope": "Both canonical editions: contents, chapters, appendices",
              "files": files, "table_count": sum(len(f["tables"]) for f in files),
              "errors": errors, "passed": not errors}
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k != "files"}, ensure_ascii=False))
    raise SystemExit(bool(errors))


if __name__ == "__main__":
    main()
