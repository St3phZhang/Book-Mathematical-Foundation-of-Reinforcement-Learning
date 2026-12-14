#!/usr/bin/env python3
"""Check the Chinese canonical edition against its reviewed English source.

This checks inventory, mathematical transcription and navigation. It does not
establish translation quality or mathematical correctness; those need review.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import re
from urllib.parse import unquote

from build_reading_edition import add_section_anchors
from check_english_edition import equation_tags, prose
from check_markdown_tables import cells


SUPPLEMENT = Path(__file__).resolve().parents[1]
DISPLAY = re.compile(r"(?m)^[ \t]*(`{3,}|~{3,})math[ \t]*\n([\s\S]*?)^[ \t]*\1[ \t]*$")
INLINE = re.compile(r"\$`([^`\n]+)`\$")
LINK = re.compile(r"!?\[[^\]\n]*\]\(([^\s)]+)\)")
URL = re.compile(r"\]\((https?://[^\s)]+)\)")


def sections(text: str) -> list[str]:
    return re.findall(r"(?m)^#{2,6}\s+((?:\d+|[A-E])\.\d+(?:\.\d+)*)\b", text)


def item_ids(text: str, label: str) -> set[str]:
    return set(re.findall(label + r"\s*(\d+\.\d+)", text, re.I))


def references(text: str) -> tuple[str, str]:
    parts = re.split(r"(?mi)^##\s+(?:References|参考文献)\s*$", text, maxsplit=1)
    return (parts[0], parts[1]) if len(parts) == 2 else (text, "")


def citations(text: str) -> Counter:
    result = Counter()
    # Read a numeric citation prefix; section/page qualifiers may be translated.
    for m in re.finditer(r"\[(\d+(?:\s*[,;–−-]\s*\d+)*)(?:[^\]\n]*)\](?!\()", prose(text)):
        for part in re.split(r"[,;]", m[1]):
            span = re.split(r"[–−-]", part)
            if len(span) == 1:
                result[int(span[0])] += 1
            else:
                result.update(range(int(span[0]), int(span[1]) + 1))
    return result


def table_shapes(text: str) -> list[dict]:
    lines = text.splitlines()
    tables = []
    fence = None
    active = None
    for i, line in enumerate(lines):
        marker = re.match(r"^\s*(`{3,}|~{3,})", line)
        if marker:
            char = marker[1][0]
            fence = None if fence == char else char
            active = None
            continue
        if fence:
            continue
        if i and "|" in line and all(re.fullmatch(r"\s*:?-{3,}:?\s*", c) for c in cells(line)):
            active = {"columns": len(cells(lines[i - 1])), "rows": 0}
            tables.append(active)
        elif active is not None:
            if "|" not in line or not line.strip():
                active = None
            else:
                active["rows"] += 1
    return tables


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    errors, warnings, files = [], [], []
    inventories = {}
    for lang in ("en", "cn"):
        inventories[lang] = sorted(
            p.relative_to(SUPPLEMENT / lang).as_posix()
            for directory in ("chapters", "appendices")
            for p in (SUPPLEMENT / lang / directory).glob("*.md")
        )
    if inventories["cn"] != inventories["en"]:
        errors.append({"kind": "file_inventory", "en": inventories["en"], "cn": inventories["cn"]})
    expected_chapters = [str(i) for i in range(11, 22)]
    chapter_ids = [Path(p).name[:2] for p in inventories["cn"] if p.startswith("chapters/")]
    if chapter_ids != expected_chapters:
        errors.append({"kind": "chapter_inventory", "actual": chapter_ids})

    for relative in inventories["en"]:
        en_path, cn_path = (SUPPLEMENT / lang / relative for lang in ("en", "cn"))
        if not cn_path.exists():
            continue
        en, cn = en_path.read_text(), cn_path.read_text()
        em, cm = [m[1] for m in DISPLAY.findall(en)], [m[1] for m in DISPLAY.findall(cn)]
        entry = {"file": relative, "display_math": len(em), "sections": len(sections(en)),
                 "tables": len(table_shapes(en)), "english_characters": len(en), "chinese_characters": len(cn)}
        if em != cm:
            errors.append({"file": relative, "kind": "display_math", "en_count": len(em), "cn_count": len(cm),
                           "different_blocks": [i + 1 for i, (a, b) in enumerate(zip(em, cm)) if a != b]})
        if equation_tags(en) != equation_tags(cn):
            errors.append({"file": relative, "kind": "equation_numbers"})
        if sections(en) != sections(cn):
            errors.append({"file": relative, "kind": "numbered_sections", "en": sections(en), "cn": sections(cn)})
        if table_shapes(en) != table_shapes(cn):
            errors.append({"file": relative, "kind": "table_inventory", "en": table_shapes(en), "cn": table_shapes(cn)})
        for key, eng, chi in (("exercises", r"Exercise", r"习题"), ("algorithms", r"Algorithm", r"算法"),
                              ("examples", r"Example", r"(?:算例|例)")):
            a, b = item_ids(en, eng), item_ids(cn, chi)
            entry[key] = sorted(a)
            if a != b:
                errors.append({"file": relative, "kind": key, "missing": sorted(a - b), "extra": sorted(b - a)})
        en_body, en_refs = references(en)
        cn_body, cn_refs = references(cn)
        if en_refs:
            ids = lambda t: re.findall(r"(?m)^\s*(\d+)\.\s", t)
            if ids(en_refs) != ids(cn_refs):
                errors.append({"file": relative, "kind": "bibliography_numbers"})
            if Counter(URL.findall(en_refs)) != Counter(URL.findall(cn_refs)):
                errors.append({"file": relative, "kind": "bibliography_urls"})
            entry["references"] = len(ids(en_refs))
            undefined = set(citations(cn_body)) - {int(i) for i in ids(cn_refs)}
            if undefined:
                errors.append({"file": relative, "kind": "undefined_citations", "numbers": sorted(undefined)})
            if citations(en_body) != citations(cn_body):
                warnings.append({"file": relative, "kind": "citation_occurrences",
                                 "en": dict(citations(en_body)), "cn": dict(citations(cn_body))})
        a, b = Counter(INLINE.findall(en)), Counter(INLINE.findall(cn))
        if a != b:
            warnings.append({"file": relative, "kind": "inline_math_inventory", "missing": dict(a - b), "extra": dict(b - a)})
        files.append(entry)

    links_checked = 0
    for path in [SUPPLEMENT / "cn/README.md", *(SUPPLEMENT / "cn" / p for p in inventories["cn"])]:
        for target in LINK.findall(prose(path.read_text())):
            if re.match(r"^[a-zA-Z][a-zA-Z0-9+.-]*:", target):
                continue
            location, separator, fragment = target.partition("#")
            destination = path if not location else (path.parent / unquote(location)).resolve()
            links_checked += 1
            if not destination.exists():
                errors.append({"file": str(path.relative_to(SUPPLEMENT)), "kind": "missing_file", "target": target})
            elif separator and destination.suffix == ".md":
                body = destination.read_text()
                _, headings = add_section_anchors(body, "check")
                explicit = set(re.findall(r'<a\s+(?:id|name)=["\']([^"\']+)["\']', body))
                if unquote(fragment) not in set(headings) | explicit:
                    errors.append({"file": str(path.relative_to(SUPPLEMENT)), "kind": "missing_anchor", "target": target})

    report = {"scope": "Chinese Chapters 11–21 and Appendices A–E against current English canonical files",
              "source_revision": "154724aa57f3412eb52a8c7427232c30ad71bbc6",
              "limitations": "Structural agreement does not establish prose fidelity; inline/citation warnings need editorial review.",
              "files": files, "file_count": len(files), "chapter_count": len(chapter_ids),
              "display_math_count": sum(f["display_math"] for f in files),
              "exercise_count": sum(len(f["exercises"]) for f in files if f["file"].startswith("chapters/")),
              "local_links_checked": links_checked, "warnings": warnings, "errors": errors, "passed": not errors}
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k != "files"}, ensure_ascii=False, indent=2))
    raise SystemExit(bool(errors))


if __name__ == "__main__":
    main()
