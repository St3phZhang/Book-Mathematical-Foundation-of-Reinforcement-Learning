# 大模型训练中的强化学习 / Reinforcement Learning for Language Models

《Mathematical Foundations of Reinforcement Learning》的独立补充教材，第 **11—21 章**。本 fork 提供中文与英文两套完整 Markdown 正文，承接原书的数学推导、网格算例、算法、问答与习题结构。

An independent supplement to *Mathematical Foundations of Reinforcement Learning*, Chapters **11–21**, with complete Chinese and English Markdown editions.

| 阅读入口 / Reading edition | 内容 / Contents |
|---|---|
| [English edition](en/README.md) | Chapters 11–21, notation, algorithm map, sources, and worked exercises |
| [中文版](cn/README.md) | 中文正文、附录及原有审阅记录 |
| [English edition review record / 英文版逐章审阅](en/review/README.md) | Content, mathematics, language, references, and revision rounds |
| [Shared numerical examples / 配套数值实验](examples/toy_text_grid.py) | Small finite-policy experiments used by both editions |

The supplement was independently written and reviewed with AI assistance. It is not an official continuation written or endorsed by the original author. The original book and course materials retain their existing attribution and status.

本目录的英文版以工作开始时 `main` 的 [`7d8b78d`](https://github.com/St3phZhang/Book-Mathematical-Foundation-of-Reinforcement-Learning/commit/7d8b78da44eab6eb6b2381cba2d488e8ece0ff48) 为中文底稿；原书核查基线为 [`05c6c97`](https://github.com/MathFoundationRL/Book-Mathematical-Foundation-of-Reinforcement-Learning/tree/05c6c971818c1bb44ad9638b22bab12a35a976c3)。中文版位于 `cn/`，英文版位于 `en/`；实验与构建脚本由两种版本共享。

## Build a continuous Markdown edition / 生成连续阅读版

Run from the repository root:

```bash
python3 LLM-RL-Supplement/scripts/build_reading_edition.py --language en --output /tmp/llm-rl-supplement-en.md --revision main
python3 LLM-RL-Supplement/scripts/build_reading_edition.py --language cn --output /tmp/llm-rl-supplement-cn.md --revision main
```

Replace `main` with a commit SHA to fix linked code and images to a particular repository revision.
