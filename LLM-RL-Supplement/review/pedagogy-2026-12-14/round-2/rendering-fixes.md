# 第二轮 GitHub Markdown 公式兼容修复记录

## 状态与范围

正文修改已完成并冻结，尚未提交或推送。检查范围为 `LLM-RL-Supplement/en/chapters`、`cn/chapters` 的第 11—21 章及两版 `appendices`，共 29 个 Markdown 文件；实际修改 24 个文件。未修改 `review`、`BOOK.md` 或 `scripts`。

本次以排版兼容修复为主。唯一新增的教学说明位于两版第 13 章，明确三条回答属于哪个根分支，并展开条件价值。未更改算法、奖励、梯度数值、引用来源或论证结论。

## 替换统计

统计单位为源代码替换发生次数；同一行可能包含多种替换。花括号与双竖线按每个定界符计数，其余按一次术语、命令或公式改写计数。

| 类型 | 次数 | 处理方式 |
|---|---:|---|
| 算子改为 \mathrm | 54 | 使用等价直立算子名；覆盖 sg、clip、tr、Cov、Var、Supp。 |
| 行内花括号 | 30 | 行内 \{、\} 改为 \lbrace、\rbrace。 |
| TRPO 定界与保护 | 2 | 两版第 13 章的 u(s,a) 使用 GitHub `$` 加反引号保护，并写成 \left. … \right\rvert。 |
| 根分支说明 | 2 | 两版第 13 章补充 R/D 分支与三回答对应及 Vπ(R) 条件平均。 |
| 算子间距 | 5 | 相邻算子或乘积增加薄空格。 |
| 行内双竖线 | 27 | 行内 \| 改为 \Vert，避免 Markdown 消去反斜线后改变双竖线。 |
| 星号命令 | 4 | 中文第 12、15 章四处 ^* 改为 ^\ast，阻止跨公式 Markdown 斜体配对。 |
| 行内空格清理 | 1 | 中文第 16 章一处逗号后的 \, 删除，仅影响空白。 |
| 行内绝对值定界 | 2 | 两版第 16 章的绝对值表达式改为 \lvert…\rvert。 |
| top 边界 | 10 | top-$p$/top-$k$ 拆开为 top $p$/top $k$。 |
| best-of-N 名称 | 11 | 使用常见术语 best-of-N / Best-of-N。 |
| pass@k 名称 | 14 | 使用常见术语 pass@k。 |
| 百分比纯文本 | 2 | 两版第 17 章的 3.15% 使用正文文本。 |
| ReST 完整式 | 7 | 把 ReST 与 EM 上标合成完整数学表达式。 |
| Bernoulli 完整式 | 2 | 把 Bernoulli 与参数括号合成完整数学表达式。 |
| 序数边界 | 2 | 将 $t$th、$i$th 改写为 indexed by 的局部句式。 |
| 显式薄空格 | 1 | 第 13 章英文式 (13.15) 的反斜线加空格改成明确的 \,。 |
| fixed q 边界 | 1 | 将 fixed-$q$ 改写为 bound with fixed $q$。 |
| size k 边界 | 1 | 将 size-$k$ subsets 改写为 subsets of size $k$。 |

54 处原算子明细：`Cov` 6 处、`Supp` 2 处、`Var` 6 处、`clip` 10 处、`sg` 28 处、`tr` 2 处。

## 文件清单

| 文件 | 修改类别与次数 |
|---|---|
| `LLM-RL-Supplement/cn/appendices/notation-and-glossary.md` | 算子改为 \mathrm 1 |
| `LLM-RL-Supplement/cn/chapters/11-language-model-as-policy.md` | 算子改为 \mathrm 2；行内花括号 2 |
| `LLM-RL-Supplement/cn/chapters/12-reward-and-kl.md` | 行内花括号 2；星号命令 2 |
| `LLM-RL-Supplement/cn/chapters/13-ppo-rlhf.md` | 算子改为 \mathrm 4；TRPO 定界与保护 1；根分支说明 1 |
| `LLM-RL-Supplement/cn/chapters/14-direct-preference-optimization.md` | 算子改为 \mathrm 4；算子间距 1；行内花括号 2 |
| `LLM-RL-Supplement/cn/chapters/15-reinforce-rloo-grpo.md` | 算子改为 \mathrm 7；算子间距 1；行内双竖线 15；行内花括号 2；星号命令 2 |
| `LLM-RL-Supplement/cn/chapters/16-stable-reasoning-optimization.md` | 算子改为 \mathrm 6；算子间距 1；行内花括号 2；行内空格清理 1；行内绝对值定界 1 |
| `LLM-RL-Supplement/cn/chapters/17-verifiable-rewards-and-exploration.md` | 算子改为 \mathrm 4；top 边界 2；best-of-N 名称 4；pass@k 名称 2；行内花括号 2；百分比纯文本 1 |
| `LLM-RL-Supplement/cn/chapters/19-offpolicy-and-systems.md` | 算子改为 \mathrm 1 |
| `LLM-RL-Supplement/cn/chapters/20-pretraining-distillation.md` | best-of-N 名称 1；ReST 完整式 4 |
| `LLM-RL-Supplement/cn/chapters/21-experiments-and-evaluation.md` | pass@k 名称 3；Bernoulli 完整式 1；行内花括号 6 |
| `LLM-RL-Supplement/en/appendices/algorithm-map.md` | best-of-N 名称 1 |
| `LLM-RL-Supplement/en/appendices/notation-and-glossary.md` | 算子改为 \mathrm 1；top 边界 1 |
| `LLM-RL-Supplement/en/appendices/source-guide.md` | pass@k 名称 2 |
| `LLM-RL-Supplement/en/appendices/validation-and-reproducibility.md` | pass@k 名称 1 |
| `LLM-RL-Supplement/en/chapters/11-language-model-as-policy.md` | 算子改为 \mathrm 2；top 边界 1；行内花括号 2 |
| `LLM-RL-Supplement/en/chapters/12-reward-and-kl.md` | 序数边界 1；行内花括号 2 |
| `LLM-RL-Supplement/en/chapters/13-ppo-rlhf.md` | 算子改为 \mathrm 3；top 边界 1；TRPO 定界与保护 1；显式薄空格 1；根分支说明 1 |
| `LLM-RL-Supplement/en/chapters/15-reinforce-rloo-grpo.md` | 算子改为 \mathrm 8；算子间距 1；行内双竖线 11 |
| `LLM-RL-Supplement/en/chapters/16-stable-reasoning-optimization.md` | 算子改为 \mathrm 5；算子间距 1；行内双竖线 1；行内花括号 2；行内绝对值定界 1 |
| `LLM-RL-Supplement/en/chapters/17-verifiable-rewards-and-exploration.md` | 算子改为 \mathrm 4；top 边界 2；best-of-N 名称 4；pass@k 名称 2；行内花括号 2；百分比纯文本 1 |
| `LLM-RL-Supplement/en/chapters/19-offpolicy-and-systems.md` | 算子改为 \mathrm 1；top 边界 3 |
| `LLM-RL-Supplement/en/chapters/20-pretraining-distillation.md` | 算子改为 \mathrm 1；best-of-N 名称 1；ReST 完整式 3；fixed q 边界 1 |
| `LLM-RL-Supplement/en/chapters/21-experiments-and-evaluation.md` | pass@k 名称 4；Bernoulli 完整式 1；序数边界 1；size k 边界 1；行内花括号 4 |

## 实质内容说明

两版第 13 章均明确：R 分支包含概率 0.5、奖励 2 和概率 0.25、奖励 0 的两条回答；D 分支包含概率 0.25、奖励 1 的回答。因此 $V^\pi(R)=(0.5\times2+0.25\times0)/0.75=4/3$，而 $V^\pi(D)=1$。分支概率、条件平均及既有梯度 0.0625 均与原算例一致；后面的 critic 偏差例子不变。

## 已完成的检查

1. 检查 29 个负责文件中的全部数学宏、词语紧贴数学定界符、行内 Markdown 特殊字符、表格行内竖线和显示公式换行。
2. 在 Markdown 层诊断中，先识别显示公式、代码与受保护数学，再对完整段落分析强调、链接或代码解析是否穿入普通数学。最终检查普通行内式 2955 个、保护行内式 2 个，未发现剩余冲突、词语或 @/连字符紧贴定界符、行内标点转义、无环境的双反斜线换行。
3. 所负责范围内 `\operatorname` 剩余 0 处。第 13 章英文式 (13.15) 原来是 TeX 显式空格加换行，未发现独立 `\\` 换行；已改用明确的薄空格。
4. 调用主代理已更新的 `scripts/check_math.cjs`，包含 GitHub 保护行内数学提取和已观测的 operatorname 拒绝检查。结果：
   - en：KaTeX 0.19.1，1848 个公式，错误 0，通过。范围包含该版目录及全部规范章节、附录。
   - cn：KaTeX 0.19.1，1778 个公式，错误 0，通过。范围包含该版目录及全部规范章节、附录。
5. `git diff --check` 通过；审阅了分支说明、TRPO 保护式、PPO 裁剪式、算子间距和名称边界的差异。
6. 未重复运行原有 33 项数值实验；新增说明仅展开原有条件平均，其他改动属于数学符号和 Markdown 排版。

## 依据与尚未检查的边界

[GitHub 官方数学语法说明](https://docs.github.com/en/get-started/writing-on-github/working-with-advanced-formatting/writing-mathematical-expressions) 明确提供普通美元定界及美元加反引号定界两种行内形式，后者用于含有 Markdown 特殊字符的表达式。本次只对已出现嵌套下划线拆分的两版 TRPO 表达式使用保护定界，其他冲突以等价命名命令或局部正文改写处理。

本地 KaTeX 与 Markdown 层诊断不能替代 GitHub 实际页面检查。仍需主代理推送后检查：

- 两版第 13 章式 (13.8)、(13.15) 及夹在 TRPO 推导中的受保护 u(s,a) 行内式，确认无宏拒绝红框，且定界反引号不显示为代码。
- 两版第 15 章的范数、Cov/tr、停止梯度公式，中文第 12、15 章原来发生跨公式星号配对的段落；确认双竖线、集合括号和星号显示完整。
- 两版第 17、20、21 章的 top p、best-of-N、ReST 上标、pass@k、Bernoulli；英文 source-guide、algorithm-map、validation-and-reproducibility 的表格。
- 新增的命名定界符 \lbrace、\rbrace、\Vert、\lvert、\rvert 通过了 KaTeX，但仍应在 GitHub 实页确认其渲染结果。
- BOOK.md 尚未重建；两版完整表格、链接及导航一致性留给主代理统一执行。

## 检查记录文件

- `/workspace/scratch/fdc058a0fe5c/round2-github-math-fixes-counts.json`：每个文件与改写类型的次数。
- `/workspace/scratch/fdc058a0fe5c/round2-markdown-fix-scan.json`：最终 Markdown 层扫描。
- `/workspace/scratch/fdc058a0fe5c/round2-math-fix-en.json`、`round2-math-fix-cn.json`：两版公式检查结果。
