# Original-book comparison units and normalization

This provenance record is for the disclosed audit, and is excluded from reader packets. The transcribed source excerpts themselves are not redistributed.

| Local unit | Source | Complete span | PDF pages (1-based) | Printed pages | Teaching task |
|---|---|---|---|---|---|
| unit_alpha.md | Chapter 2 | Complete §§2.3 and 2.4 | 5–8 | 19–22 | Motivate a mathematical object, derive its recursion step by step, interpret known/unknown quantities |
| unit_beta.md | Chapter 9 | Complete §9.4 | 20–22 | 210–212 | Translate an expectation-gradient identity into a sampled algorithm, explain its update direction and sampling assumptions |
| unit_gamma.md | Chapter 10 | Chapter introduction's actor/critic definition paragraph plus complete §10.1 including Algorithm 10.1 | 1–3 | 215–217 | Combine a policy update with learned value estimation and state an executable algorithm |
| unit_delta.md | Chapter 10 | Complete §10.2.1 and §10.2.2, including Box 10.1 and Algorithm 10.2 | 3–7 | 217–221 | Baseline invariance, variance minimization, approximation, then actor-critic |
| unit_epsilon.md | Chapter 10 | Complete §10.3.1, including Figure 10.2 | 7–10 | 221–224 | Derive a sampling correction; numerical example and support failure counterexample |

Source files are read from fork commit `919429c26b466da6b9e62799f222fb149e125079` and remain unchanged. The original PDF pages are available in `../original_text/chN-pageXX.txt` as text extraction; page images were visually inspected for the baseline proof and importance-sampling figure. All equations were manually reconstructed from extraction; the optimal-baseline proof was checked against the PDF image.

Normalization:

- Removed running headers, page numbers, chapter/section/algorithm/box/figure source numbers, bibliographic numbers and source-identifying cross references.
- Renumbered equations locally; replaced external cross references with descriptive prerequisite/topic references rather than deleting their substantive claim.
- Converted PDF mathematics to LaTeX, repaired ligatures and broken lines, normalized set fonts and conditional bars. Kept reasoning, examples, caveats and conclusions, including debatable original statements.
- Inserted a clearly marked prerequisites paragraph for each unit so a self-contained packet retains the earlier context. These short paragraphs are editorial framing; the candidate units must receive equivalent framing, and reviewers must not credit that framing as authored exposition.
- Moved algorithm boxes to the end of their sections to remove page-float interruptions without changing steps or formulas. The original A2C algorithm floats before the last sentence of §10.2.2; it is placed after that sentence here. The REINFORCE algorithm similarly appears after the section discussion here.
- In gamma, replaced the chapter intro's opening/deictic references with neutral section references and corrected the obvious article typo “an critic” to “a critic”; no mathematical content changed. Its added intro is original-source content, not newly invented exposition.
- Epsilon's figure is a direct PDF crop of the chart only, with its caption transcribed and identifier removed. To prevent filenames leaking roles, copy it under a new opaque name when constructing packets. If the reviewer cannot inspect images, provide equivalent accessibility text to both sides and disclose this limit.

The units deliberately preserve original caveats and imperfections. In particular, alpha reproduces the statement `p(r(s')|s,a)=p(s'|s,a)` (valid only under suitable uniqueness conditions, while the final next-state reward expectation is valid more generally). Beta reproduces the original local Taylor reasoning and its exploration discussion; it should not be silently upgraded in the reference. Gamma is shorter than other units (~550 prose words); use it only for comparably short integration/algorithm units or combine it with a matching complete unit, rather than padding it.

This source map must never enter fresh-context reviewer instructions. The presence of an original flaw also does not justify copying it into new instructional material.
