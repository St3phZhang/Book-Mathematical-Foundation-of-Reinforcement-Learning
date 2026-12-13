#!/usr/bin/env python3
"""Build a single Markdown reading edition from the canonical chapter files.

Run from any directory. Local chapter links become document anchors; code and
images link to the requested GitHub revision. Requires only the standard library.
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path
from urllib.parse import unquote


SUPPLEMENT = Path(__file__).resolve().parents[1]
REPOSITORY = SUPPLEMENT.parent
REPO_NAME = "St3phZhang/Book-Mathematical-Foundation-of-Reinforcement-Learning"
LINK = re.compile(r"(!?\[[^\]\n]*\])\(([^\s)]+)\)")


def heading_slug(title: str) -> str:
    """GitHub-compatible slugs for the plain headings used by these editions."""
    title = re.sub(r"<[^>]+>", "", title).lower()
    title = re.sub(r"[^\w\s-]", "", title)
    return re.sub(r"\s", "-", title.strip())


def add_section_anchors(text: str, namespace: str) -> tuple[str, dict[str, str]]:
    lines = []
    targets = {}
    counts = {}
    fence = None
    for line in text.splitlines():
        marker = re.match(r"^\s*(`{3,}|~{3,})", line)
        if marker:
            current = marker.group(1)[0]
            if fence is None:
                fence = current
            elif fence == current:
                fence = None
        heading = re.match(r"^#{1,6}\s+(.+)$", line) if fence is None else None
        if heading:
            base = heading_slug(heading.group(1))
            occurrence = counts.get(base, 0)
            counts[base] = occurrence + 1
            slug = base if occurrence == 0 else f"{base}-{occurrence}"
            target = f"{namespace}--{slug}"
            targets[slug] = target
            lines.append(f'<a id="{target}"></a>\n')
        lines.append(line)
    return "\n".join(lines), targets


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--language", choices=("cn", "en"), default="cn",
                        help="Edition to build (default: cn, for compatibility)")
    parser.add_argument("--revision", default="main", help="GitHub branch or commit SHA")
    args = parser.parse_args()

    edition = SUPPLEMENT / args.language
    chapters = sorted((edition / "chapters").glob("[0-9][0-9]-*.md"))
    if [int(p.name[:2]) for p in chapters] != list(range(11, 22)):
        raise ValueError(f"Expected all Chapters 11–21 in {edition / 'chapters'}")
    sections = [(p, "chapter-" + p.name[:2]) for p in chapters]
    sections += [
        (edition / "appendices/notation-and-glossary.md", "notation"),
        (edition / "appendices/algorithm-map.md", "algorithms"),
    ]
    if args.language == "cn":
        sections += [
            (edition / "research/roadmap-and-coverage.md", "coverage"),
            (edition / "research/source-index.md", "sources"),
            (edition / "research/validation.md", "validation"),
        ]
    else:
        sections += [
            (edition / "appendices/source-guide.md", "sources"),
            (edition / "appendices/validation-and-reproducibility.md", "validation"),
            (edition / "appendices/rl-pretraining-research.md", "research-extension"),
        ]
    anchors = {p.resolve(): anchor for p, anchor in sections}
    anchors[(edition / "README.md").resolve()] = "contents"
    prepared = {}
    heading_targets = {}
    for path, anchor in sections:
        prepared[path], heading_targets[path.resolve()] = add_section_anchors(
            path.read_text(encoding="utf-8"), anchor)
    github = f"https://github.com/{REPO_NAME}"
    raw = f"https://raw.githubusercontent.com/{REPO_NAME}/{args.revision}"
    if args.language == "cn":
        output = [
        "# 大模型训练中的强化学习：数学原理与算法\n",
        "《Mathematical Foundations of Reinforcement Learning》独立中文补充教材，第 11—21 章。\n",
        "编写与核查日期：2026-12-13。正文、算例与习题独立编写，经 AI 协助调研与交叉核查，不属于原作者撰写或审定的正式章节。\n",
        f"[分章阅读与代码]({github}/tree/{args.revision}/LLM-RL-Supplement/cn) · 仓库版本 `{args.revision}`。\n",
        "本文件汇总全部正文、带解题要点的习题、术语、算法定位、设计依据和来源。随附实验验证有限策略的数学性质；没有运行真实大模型训练。\n",
        '<a id="contents"></a>\n\n## 目录\n',
        ]
    else:
        output = [
            "# Reinforcement Learning for Language Models: Mathematical Principles and Algorithms\n",
            "An independent supplement to *Mathematical Foundations of Reinforcement Learning*, Chapters 11–21.\n",
            "English edition. Independently written with AI assistance; not an official continuation written or endorsed by the original author. Preparation and review dates are recorded in the accompanying review log.\n",
            f"[Chapter files and shared code]({github}/tree/{args.revision}/LLM-RL-Supplement/en) · Repository revision `{args.revision}`.\n",
            "This reading edition includes every chapter, worked exercises, notation, an algorithm map, a source guide, and reproducibility notes. Chapter-local reference numbers restart in each chapter.\n",
            '<a id="contents"></a>\n\n## Contents\n',
        ]
    for path, anchor in sections:
        title = path.read_text(encoding="utf-8").splitlines()[0].lstrip("# ")
        output.append(f"- [{title}](#{anchor})")
    output.append("\n---\n")

    for path, anchor in sections:
        text = prepared[path]
        protected = []

        def protect(match: re.Match[str]) -> str:
            protected.append(match.group(0))
            return f"BOOK_PROTECTED_SPAN_{len(protected) - 1}_END"

        # Math can contain expressions such as [sigma(z)-q](e_i-e_j),
        # which must not be interpreted as Markdown links.
        text = re.sub(r"(?m)^[ \t]*(`{3,}|~{3,})[^\n]*\n[\s\S]*?^[ \t]*\1[ \t]*$", protect, text)
        text = re.sub(r"\$\$[\s\S]*?\$\$", protect, text)
        text = re.sub(r"`[^`\n]*`|(?<!\\)\$[^$\n]+?(?<!\\)\$", protect, text)

        def replace(match: re.Match[str]) -> str:
            label, target = match.groups()
            if re.match(r"^[a-zA-Z][a-zA-Z0-9+.-]*:", target):
                return match.group(0)
            if target.startswith("#"):
                local = heading_targets.get(path.resolve(), {}).get(unquote(target[1:]))
                return f"{label}(#{local})" if local else match.group(0)
            location, separator, fragment = target.partition("#")
            resolved = (path.parent / location).resolve()
            if resolved in anchors and not separator and not label.startswith("!"):
                return f"{label}(#{anchors[resolved]})"
            if separator and not label.startswith("!"):
                local = heading_targets.get(resolved, {}).get(unquote(fragment))
                if local:
                    return f"{label}(#{local})"
            relative = resolved.relative_to(REPOSITORY).as_posix()
            if label.startswith("!"):
                url = f"{raw}/{relative}"
            else:
                kind = "tree" if resolved.is_dir() else "blob"
                url = f"{github}/{kind}/{args.revision}/{relative}"
            if separator:
                url += "#" + fragment
            return f"{label}({url})"

        lines = []
        fence = None
        for line in text.splitlines():
            marker = re.match(r"^\s*(`{3,}|~{3,})", line)
            if marker:
                current = marker.group(1)[0]
                if fence is None:
                    fence = current
                elif fence == current:
                    fence = None
                lines.append(line)
            else:
                lines.append(line if fence else LINK.sub(replace, line))
        rendered = "\n".join(lines)
        for index in range(len(protected) - 1, -1, -1):
            rendered = rendered.replace(f"BOOK_PROTECTED_SPAN_{index}_END", protected[index])
        output.append(f'<a id="{anchor}"></a>\n\n' + rendered + "\n\n---\n")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("\n".join(output), encoding="utf-8")
    print(f"Wrote {args.output} ({len(chapters)} chapters)")


if __name__ == "__main__":
    main()
