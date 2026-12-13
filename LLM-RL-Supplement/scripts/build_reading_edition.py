#!/usr/bin/env python3
"""Build a single Markdown reading edition from the canonical chapter files.

Run from any directory. Local chapter links become document anchors; code and
images link to the requested GitHub revision. Requires only the standard library.
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path


SUPPLEMENT = Path(__file__).resolve().parents[1]
REPOSITORY = SUPPLEMENT.parent
REPO_NAME = "St3phZhang/Book-Mathematical-Foundation-of-Reinforcement-Learning"
LINK = re.compile(r"(!?\[[^\]\n]*\])\(([^\s)]+)\)")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--revision", default="main", help="GitHub branch or commit SHA")
    args = parser.parse_args()

    chapters = sorted((SUPPLEMENT / "chapters").glob("[0-9][0-9]-*.md"))
    sections = [(p, "chapter-" + p.name[:2]) for p in chapters]
    sections += [
        (SUPPLEMENT / "appendices/notation-and-glossary.md", "notation"),
        (SUPPLEMENT / "appendices/algorithm-map.md", "algorithms"),
        (SUPPLEMENT / "research/roadmap-and-coverage.md", "coverage"),
        (SUPPLEMENT / "research/source-index.md", "sources"),
        (SUPPLEMENT / "research/validation.md", "validation"),
    ]
    anchors = {p.resolve(): anchor for p, anchor in sections}
    anchors[(SUPPLEMENT / "README.md").resolve()] = "contents"
    github = f"https://github.com/{REPO_NAME}"
    raw = f"https://raw.githubusercontent.com/{REPO_NAME}/{args.revision}"
    output = [
        "# 大模型训练中的强化学习：数学原理与算法\n",
        "《Mathematical Foundations of Reinforcement Learning》独立中文补充教材，第 11—21 章。\n",
        "编写与核查日期：2026-12-13。正文、算例与习题独立编写，经 AI 协助调研与交叉核查，不属于原作者撰写或审定的正式章节。\n",
        f"[分章阅读与代码]({github}/tree/{args.revision}/LLM-RL-Supplement) · 仓库版本 `{args.revision}`。\n",
        "本文件汇总全部正文、带解题要点的习题、术语、算法定位、设计依据和来源。随附实验验证有限策略的数学性质；没有运行真实大模型训练。\n",
        '<a id="contents"></a>\n\n## 目录\n',
    ]
    for path, anchor in sections:
        title = path.read_text(encoding="utf-8").splitlines()[0].lstrip("# ")
        output.append(f"- [{title}](#{anchor})")
    output.append("\n---\n")

    for path, anchor in sections:
        text = path.read_text(encoding="utf-8")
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
            if re.match(r"^[a-zA-Z][a-zA-Z0-9+.-]*:", target) or target.startswith("#"):
                return match.group(0)
            location, separator, fragment = target.partition("#")
            resolved = (path.parent / location).resolve()
            if resolved in anchors and not separator and not label.startswith("!"):
                return f"{label}(#{anchors[resolved]})"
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
