#!/usr/bin/env python3
"""Reproducible fixed-pair design for this editorial recheck.

Source transcriptions remain local. This wrapper reuses the maintained anonymous
packet builder, with a new declared matching design and fixed prerequisites.
"""
import importlib.util
import sys
from pathlib import Path

SUPPLEMENT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("packet_builder", SUPPLEMENT / "scripts/prepare_pedagogy_review.py")
builder = importlib.util.module_from_spec(spec)
spec.loader.exec_module(builder)

builder.PAIRS = [
    (11, 4, 5, "beta", "connect a learning objective to a sampled policy update", "medium"),
    (12, 4, 6, "alpha", "derive a global value relation from local probabilistic quantities", "medium"),
    (13, 2, 3, "delta", "construct and justify a baseline-based advantage estimator", "high"),
    (14, 2, 3, "beta", "derive and interpret the direction of a policy update", "medium"),
    (15, 3, 4, "delta", "prove baseline invariance and develop a sampled estimator", "high"),
    (16, 2, 2, "eta", "analyze averages, sample weighting, and update behavior", "medium"),
    (17, 4, 5, "alpha", "relate intermediate feedback to total expected return", "medium"),
    (18, 4, 5, "delta", "derive return-based policy credit and value baselines", "medium"),
    (19, 3, 4, "epsilon", "derive change-of-measure estimates and their failure conditions", "high"),
    (20, 2, 3, "zeta", "explain an alternating improvement procedure and the assumptions behind improvement", "medium"),
    (21, 3, 4, "eta", "interpret exact and sampled optimization calculations through a finite experiment", "medium"),
]

# Source-side context is already transcribed in every anchor; never make it
# depend on round number. This preserves a controlled comparison across rounds.
builder.ANCHOR_CONTEXT_ADDENDA = {}
_normalize = builder.normalize

def normalize(text, source, assets):
    import re
    text = re.sub(r"\$`([^`]+)`\$", lambda m: "$" + m[1] + "$", text)
    text = _normalize(text, source, assets)
    # Removed chapter numbers can refer forward as well as backward. Preserve
    # that neutral role, and repair agreement introduced by de-identification.
    text = text.replace("The prerequisite discussion answer two questions", "The next two sections answer two questions")
    text = re.sub(r"the prerequisite discussion explain\b", "the related discussion explains", text)
    text = text.replace("The prerequisite discussion instead freezes", "The second experiment instead freezes")
    text = text.replace("prerequisite discussion", "related discussion")
    # The same display layout for PDF transcriptions and Markdown originals.
    text = re.sub(r"\$\$([\s\S]*?)\$\$",
                  lambda m: "$$\n" + re.sub(r"\s+", " ", m[1]).strip() + "\n$$", text)
    # Section references in faithfully transcribed source units are already
    # descriptive; residual decimal identifiers must not reveal provenance.
    text = re.sub(r"\b(?:Lemma|Theorem|Box|Algorithm|Figure)\s+\d+(?:\.\d+)+", lambda m: m[0].split()[0], text)
    return text

builder.normalize = normalize
if __name__ == "__main__":
    builder.main()
