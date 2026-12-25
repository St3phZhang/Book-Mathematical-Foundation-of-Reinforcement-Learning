#!/usr/bin/env python3
"""Check numbers stated in the chapters and appendices, including theorems, examples and exercises.

Standard library only. This script runs every check_*.py module in chapter_examples/.
Each module recomputes values from one chapter or appendix, states its coverage in its
docstring, and raises AssertionError when a stated value does not match.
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
