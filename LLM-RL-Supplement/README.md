# 大模型训练中的强化学习 / Reinforcement Learning for Language Models

《Mathematical Foundations of Reinforcement Learning》的独立补充教材，第 **11—21 章**。本 fork 提供中文与英文两套完整 Markdown 正文，承接原书的数学推导、网格算例、算法、问答与习题结构。

An independent supplement to *Mathematical Foundations of Reinforcement Learning*, Chapters **11–21**, with complete Chinese and English Markdown editions.

| 阅读入口 / Reading edition | 内容 / Contents |
|---|---|
| [English edition](en/README.md) | Chapters 11–21, notation, algorithm map, sources, and worked exercises |
| [中文版](cn/README.md) | 中文正文、附录及原有审阅记录 |
| [Current coverage audit / 当前覆盖审查](review/coverage-and-literature-audit-2026-12-14.md) | Curriculum decisions based on actual model adoption; [model evidence ledger](review/model-training-evidence-2026-12-14.md) |
| [Bilingual pedagogy review / 双语教学审阅](review/pedagogy-review-2026-12-14.md) | Chapter revisions, fresh-context blind comparisons, and remaining limitations |
| [Independent chapter recheck / 逐章独立复审](review/independent-recheck-2026-12-14/README.md) | New full-chapter audits, anonymous comparisons, actual revisions, and round-specific verification |
| [Current independent review / 当前独立复审](review/adoption-review-2026-12-14.md) | Findings, implemented corrections, and verification for the adoption-led revision |
| [Earlier English-edition reviews / 历史英文编写审阅](en/review/README.md) | Original English preparation, mathematical checks, and earlier revision rounds |
| [Shared numerical examples / 配套数值实验](examples/toy_text_grid.py) | Small finite-policy experiments used by both editions |

The supplement was independently written and reviewed with AI assistance. It is not an official continuation written or endorsed by the original author. The original book and course materials retain their existing attribution and status.

本目录的英文版以工作开始时 `main` 的 [`7d8b78d`](https://github.com/St3phZhang/Book-Mathematical-Foundation-of-Reinforcement-Learning/commit/7d8b78da44eab6eb6b2381cba2d488e8ece0ff48) 为中文底稿；原书核查基线为 [`05c6c97`](https://github.com/MathFoundationRL/Book-Mathematical-Foundation-of-Reinforcement-Learning/tree/05c6c971818c1bb44ad9638b22bab12a35a976c3)。中文版位于 `cn/`，英文版位于 `en/`；实验与构建脚本由两种版本共享。

**当前版本：** 英文版在 2026-12-14 按重要模型的实际训练采用情况修订，并经过后续独立教学复审。中文版现以英文提交 [`154724a`](https://github.com/St3phZhang/Book-Mathematical-Foundation-of-Reinforcement-Learning/commit/154724aa57f3412eb52a8c7427232c30ad71bbc6) 为基准，完整同步第 11—21 章及附录 A—E，包括 OPD、多轮工具训练、异步采样和课程取舍。可直接阅读[中文连续版](cn/BOOK.md)或[分章目录](cn/README.md)；同步范围和验证记录见[中文同步报告](review/chinese-sync-2026-12-14/README.md)。

The Chinese edition now follows the reviewed English source at `154724aa57f3412eb52a8c7427232c30ad71bbc6`, covering Chapters 11–21 and Appendices A–E with matching mathematical content and curriculum scope. The [synchronization report](review/chinese-sync-2026-12-14/README.md) records the source revision, checks, and review limits. Earlier review records retain their historical scope.

## Build a continuous Markdown edition / 生成连续阅读版

Run from the repository root:

```bash
python3 LLM-RL-Supplement/scripts/build_reading_edition.py --language en --output /tmp/llm-rl-supplement-en.md --revision main
python3 LLM-RL-Supplement/scripts/build_reading_edition.py --language cn --output /tmp/llm-rl-supplement-cn.md --revision main
```

Replace `main` with a commit SHA to fix linked code and images to a particular repository revision.
