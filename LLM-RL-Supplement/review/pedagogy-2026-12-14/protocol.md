# Original-book comparison units and normalization

This provenance record is for the disclosed audit, and is excluded from reader packets. The transcribed source excerpts themselves are not redistributed.

| Local unit | Source | Complete span | PDF pages (1-based) | Printed pages | Teaching task |
|---|---|---|---|---|---|
| unit_alpha.md | Chapter 2 | Complete §§2.3 and 2.4 | 5–8 | 19–22 | Motivate a mathematical object, derive its recursion step by step, interpret known/unknown quantities |
| unit_beta.md | Chapter 9 | Complete §9.4 | 20–22 | 210–212 | Translate an expectation-gradient identity into a sampled algorithm, explain its update direction and sampling assumptions |
| unit_gamma.md | Chapter 10 | Chapter introduction's actor/critic definition paragraph plus complete §10.1 including Algorithm 10.1 | 1–3 | 215–217 | Combine a policy update with learned value estimation and state an executable algorithm |
| unit_delta.md | Chapter 10 | Complete §10.2.1 and §10.2.2, including Box 10.1 and Algorithm 10.2 | 3–7 | 217–221 | Baseline invariance, variance minimization, approximation, then actor-critic |
| unit_epsilon.md | Chapter 10 | Complete §10.3.1, including Figure 10.2 | 7–10 | 221–224 | Derive a sampling correction; numerical example and support failure counterexample |

Source files are read from fork commit `919429c26b466da6b9e62799f222fb149e125079` and remain unchanged. The original PDF pages were extracted locally as `chN-pageXX.txt`; these temporary transcriptions are not repository deliverables. Page images were visually inspected for the baseline proof and importance-sampling figure. All equations were manually reconstructed from extraction; the optimal-baseline proof was checked against the PDF image.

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

## Prerequisite-context correction before the final comparison

An independent method audit checked the surrounding original chapters after the second reader group. The final packets add unscored source-context summaries, with both text and hashes recorded in their manifests:

- Alpha: the preceding deterministic return/cycle examples (Chapter 2, PDF page 4, printed 18) and the continuing target-cell convention (Chapter 1, PDF/printed pages 7 and 10).
- Beta/delta: the distinct initial-distribution value, stationary value and average-reward objectives, and their occupancy weights/approximation status (Chapter 9, PDF pages 3–8, 12–15 and 19; printed 193–198, 202–205 and 209). The trajectory-reuse sampling limitation is explicitly discussed on PDF page 22, printed 212; beta already includes that discussion.
- Epsilon: finite-valued random variables and the already-proved i.i.d. sample-mean variance formula (Chapter 5, PDF pages 2 and 4; printed 78 and 80).

The anchor bodies remain unchanged. Criticisms caused by missing prerequisites in the earlier packets are not counted as defects of the original book. Rankings across this context correction are not a controlled measure of manuscript improvement.

## 执行中的方法修正

第一组后的回指修复和第二组后的前置知识补充均在报告中单列。最后一组恢复原书前文已给出的目标/占用权重、实际采样近似、continuing 网格与有限取值方差背景，不修改对照正文。双方无评分的 context 文字及哈希写入 manifest，正文哈希继续单独保留。原配对、四维标准、换序规则及允许不可比的原则保持不变。前两组由语境缺失放大的原书缺陷判断不作为达标证据，也不将跨轮排名变化全部归因于教材修改。
