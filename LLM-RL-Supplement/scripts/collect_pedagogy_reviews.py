#!/usr/bin/env python3
"""Validate completed blind reports, then disclose identities for editorial use."""
from __future__ import annotations
import argparse
import collections
import json
import shutil
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--packet-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    manifest = json.loads((args.packet_root / "SEALED_MANIFEST.json").read_text())
    expected = {p["pair_id"] for p in manifest["pairs"]}
    readers = {}
    for reader in (1, 2):
        source = args.packet_root / f"reader-{reader}" / "review.json"
        report = json.loads(source.read_text())
        items = report["pairs"]
        assert len(items) == len(expected) and {p["pair_id"] for p in items} == expected
        for p in items:
            assert p["overall"] in ("A", "B", "tie", "incomparable"), p
            assert set(p["dimensions"]) == {"clarity", "derivation", "selection", "coherence"}
            assert p["rationale"].strip()
            for value in p["dimensions"].values():
                assert value["relation"] in ("A", "B", "tie") and value["reason"].strip()
            for issue in p["issues"]:
                assert issue["unit"] in ("A", "B")
                assert issue["severity"] in ("blocking", "substantive", "minor")
                assert issue["location"] and issue["issue"] and issue["suggestion"]
        readers[reader] = {p["pair_id"]: p for p in items}
    decoded = []
    for item in manifest["pairs"]:
        pid = item["pair_id"]
        a = manifest["readers"]["1"]["assignments"][pid]
        b = manifest["readers"]["2"]["assignments"][pid]
        assert a["candidate_side"] != b["candidate_side"]
        for unit in ("candidate", "anchor"):
            assert a[unit]["normalized_sha256"] == b[unit]["normalized_sha256"]
        judgments = []
        for reader in (1, 2):
            p = readers[reader][pid]
            candidate_side = manifest["readers"][str(reader)]["assignments"][pid]["candidate_side"]
            role = lambda side: ("supplement" if side == candidate_side else "original") if side in ("A", "B") else side
            judgments.append({"reader": reader, "candidate_side": candidate_side,
                              "overall": role(p["overall"]), "comparability": p["comparability"],
                              "rationale": p["rationale"], "confidence": p["confidence"],
                              "dimensions": {k: {**v, "relation": role(v["relation"])} for k, v in p["dimensions"].items()},
                              "issues": [{**i, "role": role(i["unit"])} for i in p["issues"]]})
        labels = [j["overall"] for j in judgments]
        consensus = labels[0] if labels[0] == labels[1] else "mixed"
        decoded.append({"chapter": item["chapter"], "sections": item["sections"], "anchor": item["anchor"],
                        "pair_id": pid, "consensus": consensus, "judgments": judgments})
    report = {"round": manifest["round"], "pairs": decoded,
              "counts": dict(collections.Counter(p["consensus"] for p in decoded)),
              "interpretation": "Descriptive judgments, not independent statistical samples or an acceptance probability.",
              "opposite_orientations_and_identical_text_verified": True}
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "decoded.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    for reader in (1, 2):
        shutil.copy2(args.packet_root / f"reader-{reader}" / "review.json", args.output / f"reader-{reader}.json")
    # The audit retains source identity, but does not publish original excerpts
    # or machine-specific source paths.
    for item in manifest["pairs"]:
        item["candidate_path"] = "en/chapters/" + Path(item["candidate_path"]).name
        item["anchor_path"] = Path(item["anchor_path"]).name + " (local transcription; see anchor-sources.md)"
    (args.output / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"round": report["round"], "counts": report["counts"],
                      "opposite_orientations_verified": True}, ensure_ascii=False))
    for p in decoded:
        print(json.dumps({"chapter": p["chapter"], "overall": [j["overall"] for j in p["judgments"]],
                          "supplement_issues": [i for j in p["judgments"] for i in j["issues"] if i["role"] == "supplement"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
