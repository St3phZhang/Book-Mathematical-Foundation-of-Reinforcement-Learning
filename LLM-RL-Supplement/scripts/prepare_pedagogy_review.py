#!/usr/bin/env python3
"""Prepare anonymous, complete teaching-unit comparisons for fresh-context readers.

The anchor directory is a LOCAL editorial transcription of complete original-book
sections. It is deliberately not redistributed with this script. Source spans,
normalization decisions, hashes, and reader decisions are archived separately.
Never give the sealed manifest or repository history to a blind reader.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import shutil
import subprocess
from pathlib import Path


# Frozen before any current blind-reader result. Do not choose new anchors on the
# basis of which side won. Each span contains complete consecutive sections.
PAIRS = [
    (11, 4, 5, "delta", "derive and interpret a policy-learning estimator", "medium"),
    (12, 4, 6, "alpha", "derive a value/policy relation and connect local to global quantities", "medium"),
    (13, 2, 3, "delta", "construct a baseline/TD advantage estimator", "high"),
    (14, 2, 3, "beta", "derive a policy update and interpret its gradient", "medium"),
    (15, 3, 4, "delta", "prove baseline invariance and build a sampled update", "high"),
    (16, 2, 2, "epsilon", "explain how sample weights change an estimator", "medium"),
    (17, 4, 5, "alpha", "derive how local feedback relates to a trajectory value", "medium"),
    (18, 4, 5, "delta", "derive credit assignment and connect it to value baselines", "medium"),
    (19, 3, 4, "epsilon", "derive a change-of-measure estimator and its limits", "high"),
    (20, 2, 3, "delta", "derive a learning objective, explain approximations, and give an algorithm", "medium"),
    (21, 3, 4, "epsilon", "use an exact expectation to interpret a numerical estimator comparison", "medium"),
]

CONTEXT = {
    11: r"Inputs are x, complete responses y=(a_1,...,a_T), and pi_theta is a differentiable policy. The finite example has responses R D STOP, D R STOP, R STOP with probabilities (1/2,1/4,1/4), binary rewards (1,1,0), and softmax logits. STOP is generated and counted. A response probability is the product of token probabilities.",
    12: r"For a fixed input x, pi_ref=(1/2,1/4,1/4) has full support on R D STOP, D R STOP, R STOP. Route-preference rewards are (2,1,0), distinct from binary success. beta>0. KL(p||q)=sum_y p(y) log[p(y)/q(y)]. Finite token prefixes are states, and the terminal continuation value is zero.",
    13: r"A finite response has token states s_t=(x,a_<t); r_t is observed after a_t. The main objective uses gamma=1. Q^pi, V^pi, and A^pi=Q^pi-V^pi are known concepts. A learned critic V_phi approximates value; pi_old is a frozen sampling snapshot. The regularized reward is r_t^reg=r_t^task-beta log[pi_old(a_t|s_t)/pi_ref(a_t|s_t)], frozen during updating; the critic uses this same reward. True termination and a cut collection segment have different continuation values.",
    14: r"For fixed x, preferences satisfy P(y_i preferred to y_j)=sigma(R_i-R_j), with sigma(z)=1/(1+exp(-z)). The KL-regularized optimum, proved earlier, is pi*(y|x)=pi_ref(y|x) exp(R(x,y)/beta)/Z(x), beta>0. The three-route reference is (1/2,1/4,1/4), and route scores are (2,1,0). All relevant probabilities have common support.",
    15: r"Fix x, a differentiable policy, and a parameter-independent reward. K responses are sampled conditionally independently. R_i is a response reward and u_i=grad log pi_theta(y_i|x) its score. In the three-route example p=(1/2,1/4,1/4), R=(1,1,0), J=3/4, and the exact softmax-logit gradient is (1/8,1/16,-3/16). Baseline coefficients are held fixed while differentiating the policy loss.",
    16: r"Data come from frozen pi_old. rho_i,t=pi_theta(a_i,t|s_i,t)/pi_old(a_i,t|s_i,t). Advantages A_i are detached coefficients. Before clipping, a token contribution may be rho_i,t A_i. The four-cell grid starts at (0,0), ends at (1,1), uses R/D/L/U/STOP, and leaves the agent in place on an attempted boundary crossing. STOP counts toward response length.",
    17: r"The basic task is four-cell navigation with final binary success R. Prefixes determine unfinished states and a fixed continuation policy is mu. A dense feedback may be added after each action. r_t is reward after action t; gamma is a discount. A finite episode stops at T, including an unsuccessful stop or budget termination. Earlier discussion distinguished a label of local validity from the chance of eventually succeeding.",
    18: r"A turn action u_j is a complete model output with probability equal to the product of its token probabilities. h_j is visible history and c_j=C(h_j) a fixed context rule. The environment and initial-state probabilities are theta-independent, so grad log p_theta(tau)=sum_j grad log pi_theta(u_j|c_j). The navigation task has one of two intermediate cells blocked with equal probability; QUERY reveals it, at cost c. A direct route guess succeeds with probability 1/2.",
    19: r"pi_theta is the target policy and mu the actual fixed behavior distribution, including decoding choices. For the initial temperature example, target probabilities (0.8,0.2) are sampled with temperature two, giving mu=(2/3,1/3); only the second action earns one. s may denote a complete observable history. The finite environment and initial task distribution are the same unless explicitly stated. sg denotes stop-gradient.",
    20: r"pi_old is a frozen generator; pi_theta is the policy to fit. x is a task and y a complete response, including STOP. The three-route distribution is (1/2,1/4,1/4), with binary rewards (1,1,0). Maximum likelihood minimizes cross-entropy. Jensen's inequality for concave log is log E[Z] >= E[log Z]. In expectation-maximization, the E-step forms a latent posterior at a frozen parameter, and the M-step fits with that posterior held fixed.",
    21: r"The finite policy is a softmax over R D STOP, D R STOP, R STOP. pi_ref=(1/2,1/4,1/4). Binary navigation success is (1,1,0), while preference scores may be (2,1,0). Bradley-Terry uses sigma(R_i-R_j). The analytical KL-regularized optimum is proportional to pi_ref exp(R/beta). RLOO subtracts the mean reward of the other independent samples. The figures report finite-policy teaching calculations, not actual language-model training.",
}

# Added after an independent audit of prerequisites in the surrounding book.
# These summarize earlier source material; they do not repair the anchor text.
# They are unscored and are recorded verbatim in the disclosed manifests.
ANCHOR_CONTEXT_ADDENDA = {
    "alpha": "The preceding deterministic examples compared discounted returns and expressed a four-state cycle as simultaneous relations v_i=r_i+gamma v_next. The running grid convention permits continued actions and rewards at the target; reaching that target does not impose zero continuation value.",
    "beta": "Earlier definitions distinguish fixed-initial-weight value J=sum_s d0(s)v_pi(s), stationary average value, and average reward. The first uses discounted occupancy weights rho_pi(s)=sum_{k>=0} gamma^k Pr(S_k=s|S_0~d0). Stationary formulations use d_pi; the discounted formula is explicitly an approximation, while the undiscounted average-reward theorem uses differential values. The generic policy-gradient notation summarizes these distinct cases, rather than fixing one universal J and eta. The running grid task can continue after reaching its target.",
    "delta": "Earlier definitions distinguish fixed-initial-weight value J=sum_s d0(s)v_pi(s), stationary average value, and average reward. The first uses discounted occupancy weights rho_pi(s)=sum_{k>=0} gamma^k Pr(S_k=s|S_0~d0). Stationary formulations use d_pi; the discounted formula is explicitly an approximation, while the undiscounted average-reward theorem uses differential values. The generic policy-gradient notation summarizes these distinct cases, rather than fixing one universal J and eta. The earlier sampling discussion explicitly says that reusing every sample of an episode for parameter updates does not strictly follow ideal S~eta, A~pi sampling. The running grid task permits continued actions and rewards at its target. Reaching the target is therefore not automatically the end of all future rewards.",
    "epsilon": "Earlier mean-estimation material considered a random variable taking values in a finite set of real numbers and derived E[xbar]=E[X] and Var(xbar)=Var(X)/n for i.i.d. samples. The two-point example below is within that setting. Any claim extending beyond this finite setting should be assessed separately.",
}

RUBRIC = """# Independent assessment of anonymous teaching units

Read only INDEX.md, the assigned pair files, and their linked local images in
this packet. Do not inspect any other folder, repository, previous review,
source map, or network resource. These are anonymous teaching units; their
provenance is intentionally unavailable. You have not been asked to favor a
particular unit, style, length, topic, algorithm, or publication era.

Audience: readers who know undergraduate probability/linear algebra and the
foundations of reinforcement learning through policy gradients and actor-critic.
Editorial prerequisite/context paragraphs are supplied for both units. They are
not part of the authored exposition and must not earn or lose writing credit.
Assess the complete units relative to their declared learning tasks. A more
advanced topic is not automatically worse; flag imperfect task/length matching.
Equations and technical names are intentionally retained. Do not infer or report
authorship or guess which unit is the revision target.

For every pair evaluate four dimensions, with concrete reasons:
1. Teaching clarity: motivation, definitions, interpretation, worked examples.
2. Derivation completeness: logical steps, assumptions, correct mathematics.
3. Content selection: necessary detail versus distracting or missing material.
4. Narrative coherence: a readable path from problem to derivation and use.

Give an overall relation A / B / tie / incomparable. A tie is a legitimate
outcome; do not require a winner when the evidence is small or matching weak.
Separate blocking mathematical errors, substantive teaching gaps, and minor
editorial improvements. Name the offending expression or reasoning step and
explain its consequence. Evaluate both units. Avoid long verbatim quotations.
Inspect linked figures with an image viewer if they are relevant. Record any
unreadable or missing visual rather than imagining its contents.

Write review.json with this schema (all pair IDs in INDEX.md must appear):
{
  "reader_notes": "limits of what was actually inspected",
  "pairs": [{
    "pair_id": "opaque ID from filename",
    "overall": "A|B|tie|incomparable",
    "comparability": "high|medium|low",
    "dimensions": {
      "clarity": {"relation":"A|B|tie", "reason":"..."},
      "derivation": {"relation":"A|B|tie", "reason":"..."},
      "selection": {"relation":"A|B|tie", "reason":"..."},
      "coherence": {"relation":"A|B|tie", "reason":"..."}
    },
    "rationale": "specific comparative justification, not only scores",
    "issues": [{"unit":"A|B", "severity":"blocking|substantive|minor",
                "location":"formula or paragraph", "issue":"...", "suggestion":"..."}],
    "confidence": "high|medium|low"
  }]
}

Do not edit the materials. Save only your review.json at the instructed output
path. If no real defect is found, do not manufacture one to fill an issue list.
"""


def sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def select_sections(text: str, chapter: int, first: int, last: int) -> str:
    pieces = re.split(r"(?m)(?=^## )", text)
    found = []
    numbers = []
    for piece in pieces:
        m = re.match(rf"## {chapter}\.(\d+)\b", piece)
        if m and first <= int(m[1]) <= last:
            found.append(piece.rstrip())
            numbers.append(int(m[1]))
    if numbers != list(range(first, last + 1)):
        raise ValueError((chapter, first, last, numbers))
    return "\n\n".join(found) + "\n"


def normalize(text: str, source: Path, assets: Path) -> str:
    # The maintained edition uses GitHub math fences and explicit visible
    # equation numbers. Normalize both publishing styles to the same anonymous
    # display form, without changing the mathematical expression or numbering.
    text = re.sub(r"(?m)^([ \t]*)```math[ \t]*\n([\s\S]*?)^\1```[ \t]*$",
                  lambda m: m[1] + "$$\n" + m[2].rstrip() + "\n" + m[1] + "$$", text)
    text = re.sub(r"\\qquad\s*\\text\{\((\d+(?:\.\d+)*[a-z]?)\)\}",
                  lambda m: r"\tag{" + m[1] + "}", text)
    # Retain illustrations; opaque content-addressed names carry no source role.
    def image(m):
        src = (source.parent / m[2]).resolve()
        digest = hashlib.sha256(src.read_bytes()).hexdigest()[:12]
        dest = assets / ("visual_" + digest + ".png")
        if src.suffix.lower() == ".svg":
            try:
                import cairosvg
                cairosvg.svg2png(url=str(src), write_to=str(dest))
            except ImportError:
                subprocess.run(["convert", "-background", "white", str(src), str(dest)], check=True)
        else:
            shutil.copyfile(src, dest)
        return f"![{m[1]}](assets/{dest.name})"
    text = re.sub(r"!\[([^\]]*)\]\(([^)]+)\)", image, text)
    # Links and citations are prose only: [0,1] is a mathematical interval,
    # and [sigma(z)-q](e_i-e_j) is a product, not a Markdown hyperlink.
    chunks = re.split(r"(\$\$[\s\S]*?\$\$|(?<!\\)\$[^$\n]+?(?<!\\)\$)", text)
    for i in range(0, len(chunks), 2):
        chunks[i] = re.sub(r"(?<!!)\[([^\]]*)\]\(([^)]+)\)", r"\1", chunks[i])
        chunks[i] = re.sub(r"\[(?:\d+(?:[–,;\s-]+\d+)*)(?:,\s*[^\]]*)?\]", "", chunks[i])
    text = "".join(chunks)
    # Remove displayed source section numbers but leave all content and steps.
    text = re.sub(r"(?m)^(#{1,6})\s+\d+(?:\.\d+)*\.?\s+", r"\1 ", text)
    text = re.sub(r"\b(Example|Algorithm|Exercise|Box|Figure)\s+\d+(?:\.\d+)+[.:]?", r"\1:", text)
    # Preserve the meaning of external cross-references without introducing
    # grammatical placeholders that would unfairly count against a unit.
    text = text.replace("three Chapter 11 responses", "three responses in the editorial context")
    text = text.replace("a softmax to obtain (11.1)", "a softmax to obtain the response distribution in the editorial context")
    text = text.replace("last line uses (11.3)", "last line uses the response/token factorization in the editorial context")
    text = text.replace("the exact gradient in (15.5)", "the exact logit gradient given in the editorial context")
    text = text.replace("and (18.5) give", "and the trajectory score identity in the editorial context give")
    text = text.replace("recovers (12.7)", "recovers the regularized optimal policy stated in the editorial context")
    text = text.replace("from the frozen old policy in (13.1)", "from the frozen old policy as specified in the editorial context")
    tags = re.findall(r"\\tag\{([^}]+)\}", text)
    mapping = {old: str(i + 1) for i, old in enumerate(dict.fromkeys(tags))}
    text = re.sub(r"\\tag\{([^}]+)\}", lambda m: r"\tag{" + mapping[m[1]] + "}", text)
    text = re.sub(r"\(((?:1[1-9]|2[01])\.\d+[a-z]?)\)", lambda m: "(" + mapping.get(m[1], "prerequisite identity") + ")", text)
    text = re.sub(r"\b(?:Chapter|Section)s?\s+\d+(?:\.\d+)*(?:\s*(?:,|and|–|-)\s*\d+(?:\.\d+)*)*", "the prerequisite discussion", text)
    text = re.sub(r"(?m)(^|[.!?]\s+)(the prerequisite discussion)", lambda m: m[1] + "The prerequisite discussion", text)
    text = re.sub(r"\bthe original book\b|\b(?:this|the) supplement\b", "the surrounding text", text, flags=re.I)
    text = text.replace("DeepSeek-V3.2", "the cited training report")
    text = re.sub(r"[ \t]+\n", "\n", text)
    # Align the shallowest authored heading to level 2 under Unit A/B.
    levels = [len(m[1]) for m in re.finditer(r"(?m)^(#{1,6}) ", text)]
    shift = 2 - min(levels) if levels else 0
    text = re.sub(r"(?m)^(#{1,6}) ", lambda m: "#" * min(6, len(m[1]) + shift) + " ", text)
    return text.strip() + "\n"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--chapter-root", type=Path, required=True)
    p.add_argument("--anchor-dir", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--round", type=int, required=True)
    p.add_argument("--seed", type=int, required=True)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(f"{args.seed}:round:{args.round}")
    records = []
    for chapter, start, end, anchor, task, comparability in PAIRS:
        pair_id = f"{rng.getrandbits(48):012x}"
        candidate_path, = args.chapter_root.glob(f"{chapter}-*.md")
        candidate = select_sections(candidate_path.read_text(), chapter, start, end)
        anchor_path = args.anchor_dir / f"unit_{anchor}.md"
        original = anchor_path.read_text()
        m = re.search(r"\*\*Prerequisites\.\*\*\s*(.*?)\n\n", original, re.S)
        prerequisite = m[1] if m else "Standard reinforcement-learning foundations."
        if args.round >= 3 and anchor in ANCHOR_CONTEXT_ADDENDA:
            prerequisite += " " + ANCHOR_CONTEXT_ADDENDA[anchor]
        if m:
            original = original[:m.start()] + original[m.end():]
        records.append({"pair_id": pair_id, "chapter": chapter, "sections": [start, end],
                        "anchor": anchor, "task": task, "planned_comparability": comparability,
                        "candidate_path": str(candidate_path), "anchor_path": str(anchor_path),
                        "candidate_text": candidate, "anchor_text": original,
                        "candidate_context": CONTEXT[chapter], "anchor_context": prerequisite,
                        "candidate_first_reader_1": bool(rng.getrandbits(1))})
    manifest = {"round": args.round, "seed": args.seed, "pair_selection_frozen": True,
                "readers": {}, "pairs": []}
    for reader in (1, 2):
        dest = args.out / f"reader-{reader}"
        (dest / "assets").mkdir(parents=True, exist_ok=True)
        (dest / "RUBRIC.md").write_text(RUBRIC)
        order = records.copy()
        random.Random(f"{args.seed}:{args.round}:reader:{reader}").shuffle(order)
        manifest["readers"][str(reader)] = {"order": [r["pair_id"] for r in order], "assignments": {}}
        lines = ["# Assigned reading order", "", "Read RUBRIC.md first. Then read these complete pair files in this order:", ""]
        for item in order:
            first = item["candidate_first_reader_1"] if reader == 1 else not item["candidate_first_reader_1"]
            sides = ("candidate", "anchor") if first else ("anchor", "candidate")
            blocks = [f"# Pair {item['pair_id']}", "",
                      "Shared teaching task: " + item["task"] + ".", ""]
            hashes = {}
            for side, unit in zip(("A", "B"), sides):
                context = item[unit + "_context"]
                body = normalize(item[unit + "_text"], Path(item[unit + "_path"]), dest / "assets")
                hashes[unit] = {"normalized_sha256": sha(body), "whitespace_tokens": len(body.split()),
                                "editorial_context": context, "editorial_context_sha256": sha(context)}
                blocks += [f"# Unit {side}", "", "**Editorial context (unscored):** " + context, "", body, "---", ""]
            content = "\n".join(blocks)
            file = f"pair_{item['pair_id']}.md"
            (dest / file).write_text(content)
            lines.append(f"- [{item['pair_id']}]({file})")
            manifest["readers"][str(reader)]["assignments"][item["pair_id"]] = {
                "candidate_side": "A" if first else "B", "packet_sha256": sha(content), **hashes}
        (dest / "INDEX.md").write_text("\n".join(lines) + "\n")
    for item in records:
        manifest["pairs"].append({k: v for k, v in item.items() if not k.endswith("_text") and not k.endswith("_context")})
    # This path is outside both reader folders. It MUST NOT be shared with them.
    (args.out / "SEALED_MANIFEST.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({"round": args.round, "pairs": len(records), "readers": 2,
                      "out": str(args.out), "opposite_orientations": True}))


if __name__ == "__main__":
    main()
