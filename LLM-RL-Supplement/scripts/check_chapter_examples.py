#!/usr/bin/env python3
"""Check the numbers in Sections 13.9, 16.8, 18.3, 18.4, 20.10, 21.4.5, 23.6 and Appendix G, with their exercises.

Standard library only. Each module in chapter_examples/ recomputes one chapter's
examples and raises AssertionError when a stated value does not match.
"""
import importlib.util
import json
from pathlib import Path


def main():
    checked = {}
    for path in sorted((Path(__file__).parent / "chapter_examples").glob("check_*.py")):
        spec = importlib.util.spec_from_file_location(path.stem, path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        checked[path.stem.removeprefix("check_")] = len(module.main())
    print(json.dumps({"passed": True, "values_checked_by_chapter": checked}, indent=2))


if __name__ == "__main__":
    main()
