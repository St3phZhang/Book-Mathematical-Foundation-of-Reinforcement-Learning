#!/usr/bin/env python3
"""Check completeness, local navigation, and citation closure of the English edition.

This is a document integrity check, not a proof of the mathematics or evidence.
Run the numerical example and read the independent reviews for those checks.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from urllib.parse import unquote
from build_reading_edition import add_section_anchors

SUPPLEMENT = Path(__file__).resolve().parents[1]
REPO = SUPPLEMENT.parent


def prose(text: str) -> str:
    text = re.sub(r"(?m)^\s*(`{3,}|~{3,})[^\n]*\n[\s\S]*?^\s*\1\s*$", "", text)
    text = re.sub(r"\$\$[\s\S]*?\$\$", "", text)
    return re.sub(r"`[^`\n]*`|(?<!\\)\$[^$\n]+?(?<!\\)\$", "", text)


def equation_tags(text: str) -> list[str]:
    """Read both LaTeX tags and the equivalent explicit GitHub math labels."""
    pattern = r"\\tag\{([^}]+)\}|\\qquad\s*\\text\{\(([^{}()\n]+)\)\}"
    return [match.group(1) or match.group(2) for match in re.finditer(pattern, text)]


def citation_numbers(text: str) -> set[int]:
    numbers = set()
    for match in re.finditer(r"\[(\d+(?:\s*[,;–−-]\s*\d+)*)\](?!\()", text):
        for part in re.split(r"[,;]", match.group(1)):
            span = re.split(r"[–−-]", part)
            if len(span) == 1:
                numbers.add(int(span[0]))
            else:
                numbers.update(range(int(span[0]), int(span[1]) + 1))
    return numbers


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    errors = []
    chapters = []
    en = SUPPLEMENT / "en"
    paths = sorted((en / "chapters").glob("[0-9][0-9]-*.md"))
    if [int(p.name[:2]) for p in paths] != list(range(11, 22)):
        errors.append("The English edition must contain exactly Chapters 11–21.")
    for path in paths:
        text = path.read_text(encoding="utf-8")
        # The adoption-led English revision moves the optional Chapter 20
        # research derivations to a named appendix. Preserve their inventory
        # without requiring them to remain compulsory chapter material.
        migrations = []
        if path.name.startswith("20-"):
            migrations = [en / "appendices/rl-pretraining-research.md"]
        migrated_tags = set()
        for moved in migrations:
            migrated_tags.update(equation_tags(moved.read_text(encoding="utf-8")))
        # Chapter 14 deliberately replaces its long research-variant catalogue
        # with an adopted DPO recipe. The remaining equations are renumbered;
        # this explicit retirement is documented in the adoption audit.
        retired_tags = {f"14.{i}" for i in range(15, 19)} if path.name.startswith("14-") else set()
        # The bilingual pedagogy revision adds the adopted chosen-NLL teaching
        # equation to Chinese as 14.19. English already teaches it as 14.13.
        # The curricula have different optional sections; record this mapping
        # explicitly instead of duplicating or renumbering a correct equation.
        renumbered_tags = {"14.19": "14.13"} if path.name.startswith("14-") else {}
        source = (SUPPLEMENT / "cn/chapters" / path.name).read_text(encoding="utf-8")
        expected_exercises = set(re.findall(r"习题\s*(\d+\.\d+)", source))
        exercises = set(re.findall(r"(?i)Exercise\s+(\d+\.\d+)", text))
        if expected_exercises - exercises:
            errors.append(f"{path.name}: missing exercise IDs {sorted(expected_exercises-exercises)}")
        expected_algorithms = set(re.findall(r"算法\s*(\d+\.\d+)", source))
        algorithms = set(re.findall(r"(?i)Algorithm\s+(\d+\.\d+)", text))
        retired_algorithms = {"14.4"} if path.name.startswith("14-") else set()
        if expected_algorithms - algorithms - retired_algorithms:
            errors.append(f"{path.name}: missing algorithm IDs {sorted(expected_algorithms-algorithms-retired_algorithms)}")
        source_tags = set(equation_tags(source))
        tags = equation_tags(text)
        mapped_source_tags = {old for old, new in renumbered_tags.items() if new in tags}
        if source_tags - set(tags) - migrated_tags - retired_tags - mapped_source_tags:
            errors.append(f"{path.name}: missing source equation tags {sorted(source_tags-set(tags)-migrated_tags-retired_tags-mapped_source_tags)}")
        if len(tags) != len(set(tags)):
            errors.append(f"{path.name}: repeated equation tags")
        parts = re.split(r"(?mi)^##\s+(?:Chapter\s+)?References\s*$", text, maxsplit=1)
        if len(parts) != 2:
            errors.append(f"{path.name}: no References section")
            bibliography = set()
            cited = set()
        else:
            bibliography = {int(n) for n in re.findall(r"(?m)^\s*(\d+)\.\s", parts[1])}
            cited = citation_numbers(prose(parts[0]))
            if cited - bibliography:
                errors.append(f"{path.name}: undefined citations {sorted(cited-bibliography)}")
        han = re.findall(r"[\u3400-\u4dbf\u4e00-\u9fff]", prose(text))
        if han:
            errors.append(f"{path.name}: {len(han)} unexpected Chinese characters in English prose")
        chapters.append({"chapter": int(path.name[:2]), "file": str(path.relative_to(REPO)),
                         "whitespace_tokens": len(text.split()),
                         "equation_tags": len(tags), "exercises": sorted(exercises),
                         "migrated_equation_tags": sorted(migrated_tags),
                         "retired_equation_tags": sorted(retired_tags),
                         "renumbered_equation_tags": renumbered_tags,
                         "algorithms": sorted(algorithms),
                         "retired_algorithm_ids": sorted(retired_algorithms),
                         "references": len(bibliography),
                         "uncited_reference_numbers": sorted(bibliography-cited)})
    for path in sorted((en / "appendices").glob("*.md")):
        body = path.read_text(encoding="utf-8")
        tags = equation_tags(body)
        if len(tags) != len(set(tags)):
            errors.append(f"{path.name}: repeated equation tags")
        parts = re.split(r"(?mi)^##\s+(?:Chapter\s+)?References\s*$", body, maxsplit=1)
        if len(parts) == 2:
            bibliography = {int(n) for n in re.findall(r"(?m)^\s*(\d+)\.\s", parts[1])}
            undefined = citation_numbers(prose(parts[0])) - bibliography
            if undefined:
                errors.append(f"{path.name}: undefined citations {sorted(undefined)}")
    files_checked = 0
    links_checked = 0
    for path in [SUPPLEMENT / "README.md", REPO / "Readme.md", *en.rglob("*.md"),
                 *(SUPPLEMENT / "cn").rglob("*.md")]:
        if path.name == "BOOK.md":
            continue
        text = path.read_text(encoding="utf-8")
        files_checked += 1
        if text.count("<details>") != text.count("</details>"):
            errors.append(f"{path.relative_to(REPO)}: unbalanced details block")
        for target in re.findall(r"!?\[[^\]\n]*\]\(([^\s)]+)\)", prose(text)):
            if re.match(r"^[a-zA-Z][a-zA-Z0-9+.-]*:", target):
                continue
            location, separator, fragment = target.partition("#")
            location = unquote(location)
            destination = path if not location else path.parent / location
            links_checked += 1
            if not destination.exists():
                errors.append(f"{path.relative_to(REPO)}: broken local link {target}")
            elif separator and destination.suffix == ".md":
                body = destination.read_text(encoding="utf-8")
                _, headings = add_section_anchors(body, "check")
                explicit = set(re.findall(r'<a\s+(?:id|name)=["\']([^"\']+)["\']', body))
                if unquote(fragment) not in set(headings) | explicit:
                    errors.append(f"{path.relative_to(REPO)}: missing local anchor {target}")
    report = {"scope": "English canonical chapters plus bilingual local-file navigation",
              "chapters": chapters, "chapter_count": len(chapters),
              "exercise_count": sum(len(c["exercises"]) for c in chapters),
              "files_checked": files_checked, "local_links_checked": links_checked,
              "errors": errors, "passed": not errors}
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
