# 第三轮显示公式格式修复记录

## 完成状态

转换及定向验证已完成，正文与两项检查脚本已冻结，尚未提交或推送。范围为两版 README、规范 chapters、规范 appendices，共 31 个 Markdown 文件；其中 26 个含显示公式的文件发生变更。另更新 2 个检查脚本。未修改教学内容、review、BOOK.md 或 prepare_pedagogy_review.py。

基准提交：`1af867cd0ec9a2510d867a44c94698531608d8db`。

## 转换方式

将独占行的 `$$` 显示定界符替换为 GitHub 官方支持的 `math` 围栏；将 `\tag{编号}` 原位替换为 `\qquad\text{(编号)}`。编号值、所在位置、其余 TeX 字节及普通正文均保留。

所有 391 个原编号均位于 aligned、cases 等环境之外；转换后再次检查，显式编号位于这些环境内部的数量仍为 0。因此无需移动公式或改变对齐结构。第 17 章两版各有两个带三空格缩进的显示块，保留了原有列表缩进。

示例：

````markdown
```math
\widehat V_t=\mathrm{sg}\left(\widehat A_t+V_{\mathrm{old}}(s_t)\right),
\qquad\text{(13.8)}
```
````

[GitHub 官方数学语法说明](https://docs.github.com/en/get-started/writing-on-github/working-with-advanced-formatting/writing-mathematical-expressions) 明确支持 math 围栏显示公式。显式文本编号用于避开主代理在基准提交实页观察到的 mlabeledtr 布局问题；最终页面效果仍由主代理发布后复验。

## 转换计数

| 版本 | 检查文件 | 修改文件 | 显示公式块 | 编号转换 |
|---|---:|---:|---:|---:|
| en | 17 | 14 | 345 | 198 |
| cn | 14 | 12 | 318 | 193 |
| 合计 | 31 | 26 | 663 | 391 |

两版 README 均不含显示公式，已检查且无需修改。规范范围内剩余 `$$` 显示定界行 0 个，剩余 `\tag` 命令 0 个，新 math 围栏 663 个。

### 各文件清单

| 文件 | 显示块 | 编号 | 反向还原完全一致 |
|---|---:|---:|---|
| `LLM-RL-Supplement/en/README.md` | 0 | 0 | 是 |
| `LLM-RL-Supplement/en/chapters/11-language-model-as-policy.md` | 21 | 18 | 是 |
| `LLM-RL-Supplement/en/chapters/12-reward-and-kl.md` | 34 | 14 | 是 |
| `LLM-RL-Supplement/en/chapters/13-ppo-rlhf.md` | 39 | 20 | 是 |
| `LLM-RL-Supplement/en/chapters/14-direct-preference-optimization.md` | 23 | 14 | 是 |
| `LLM-RL-Supplement/en/chapters/15-reinforce-rloo-grpo.md` | 36 | 22 | 是 |
| `LLM-RL-Supplement/en/chapters/16-stable-reasoning-optimization.md` | 31 | 18 | 是 |
| `LLM-RL-Supplement/en/chapters/17-verifiable-rewards-and-exploration.md` | 40 | 15 | 是 |
| `LLM-RL-Supplement/en/chapters/18-multiturn-agent-rl.md` | 32 | 17 | 是 |
| `LLM-RL-Supplement/en/chapters/19-offpolicy-and-systems.md` | 32 | 18 | 是 |
| `LLM-RL-Supplement/en/chapters/20-pretraining-distillation.md` | 22 | 19 | 是 |
| `LLM-RL-Supplement/en/chapters/21-experiments-and-evaluation.md` | 21 | 13 | 是 |
| `LLM-RL-Supplement/en/appendices/algorithm-map.md` | 0 | 0 | 是 |
| `LLM-RL-Supplement/en/appendices/notation-and-glossary.md` | 1 | 0 | 是 |
| `LLM-RL-Supplement/en/appendices/rl-pretraining-research.md` | 12 | 10 | 是 |
| `LLM-RL-Supplement/en/appendices/source-guide.md` | 0 | 0 | 是 |
| `LLM-RL-Supplement/en/appendices/validation-and-reproducibility.md` | 1 | 0 | 是 |
| `LLM-RL-Supplement/cn/README.md` | 0 | 0 | 是 |
| `LLM-RL-Supplement/cn/chapters/11-language-model-as-policy.md` | 21 | 18 | 是 |
| `LLM-RL-Supplement/cn/chapters/12-reward-and-kl.md` | 32 | 12 | 是 |
| `LLM-RL-Supplement/cn/chapters/13-ppo-rlhf.md` | 37 | 20 | 是 |
| `LLM-RL-Supplement/cn/chapters/14-direct-preference-optimization.md` | 34 | 19 | 是 |
| `LLM-RL-Supplement/cn/chapters/15-reinforce-rloo-grpo.md` | 33 | 22 | 是 |
| `LLM-RL-Supplement/cn/chapters/16-stable-reasoning-optimization.md` | 25 | 18 | 是 |
| `LLM-RL-Supplement/cn/chapters/17-verifiable-rewards-and-exploration.md` | 35 | 15 | 是 |
| `LLM-RL-Supplement/cn/chapters/18-multiturn-agent-rl.md` | 25 | 17 | 是 |
| `LLM-RL-Supplement/cn/chapters/19-offpolicy-and-systems.md` | 31 | 18 | 是 |
| `LLM-RL-Supplement/cn/chapters/20-pretraining-distillation.md` | 27 | 23 | 是 |
| `LLM-RL-Supplement/cn/chapters/21-experiments-and-evaluation.md` | 17 | 11 | 是 |
| `LLM-RL-Supplement/cn/appendices/algorithm-map.md` | 0 | 0 | 是 |
| `LLM-RL-Supplement/cn/appendices/notation-and-glossary.md` | 1 | 0 | 是 |

## 不变性核验

1. **逐公式比较。** 按文件与原顺序提取显示块，分别去除旧 `\tag{…}` 和新 `\qquad\text{(…)}` 编号样式后，逐字节比较其余 TeX。663/663 个显示公式完全相同；每个公式对应的编号列表也完全相同。逐式记录包含文件、块序号、编号列表与规范化 TeX 的 SHA-256。
2. **整文件反向还原。** 将新围栏和显式编号还原为旧显示定界与 `\tag` 后，31/31 个受检文件逐字节等于转换前快照。这同时证明普通正文、行内数学、链接及未改写部分未发生变化。
3. **公式库存。** 新版数学检查器的每文件显示式、行内式计数与转换前检查结果完全相同，未因围栏剔除而漏检数学。
4. **编号及章节库存。** 新版完整性检查器各章的方程数、迁移编号、退役编号、编号映射、习题、算法及引用记录与转换前一致。所有原库存约束和差集、重复检查保持原样。

## 检查脚本改动

### scripts/check_math.cjs

在同一次围栏遍历中先收集 math 的 TeX，再移除普通代码内容。旧 `$$` 及美元加反引号保护的行内式仍可识别。保留已观测的 operatorname 兼容性检查。

定向内存夹具同时包含新数学围栏、旧 `$$`、普通代码、四反引号围栏内的数学示例及两种行内定界。结果为 2 个显示式、2 个行内式；普通代码和嵌套示例均被排除，0 编译错误。

### scripts/check_english_edition.py

新增统一的 equation_tags 提取函数，识别旧 `\tag{…}` 与新 `\qquad\text{(…)}`。规范章节、中文对照、迁移附录与普通附录均使用同一函数。提取结果仍保留顺序和重复项，未改动编号覆盖、迁移、退役、映射或重复的判断规则。

混合新旧编号夹具正确得到 `13.8, 13.12, 13.8`，重复编号未被提前去重；普通的括号文本不作为编号处理。

## 定向验证结果

| 检查 | 结果 |
|---|---|
| en 公式编译 | 1848 式：显示 345、行内 1503；0 错误；每文件数量与转换前相同 |
| cn 公式编译 | 1778 式：显示 318、行内 1460；0 错误；每文件数量与转换前相同 |
| 英文完整性及双语本地导航检查 | 通过，274 个本地链接，0 错误 |
| 显式编号环境位置 | 391 个编号均在对齐等环境之外 |
| git diff --check | 通过 |
| 逐式 TeX 比较 | 663/663 一致 |
| 整文件反向还原 | 31/31 一致 |

没有重复运行广泛数学审阅或 33 项数值实验。本次转换由逐字节不变性验证覆盖，后续工作是重新构建阅读版及实际 GitHub 布局复验。

## 交接与剩余验证

主代理需重建 BOOK.md，发布后复查第 13 章式 (13.8)、(13.12) 的单行布局与高度，并检查显示块中的集合括号、显式编号及多行对齐。本代理未在 GitHub 实页验证新格式，不将 KaTeX 通过等同于 GitHub 布局通过。

主代理管理的匿名材料归一化应继续将数学围栏还原为统一显示形式、显式编号还原为 `\tag`；本次保留其余 TeX 字节，便于确认第三组盲评材料与最终排版的内容一致。

## 记录文件

- `/workspace/scratch/fdc058a0fe5c/round3-display-equivalence.json`：663 个公式逐项比较、编号及哈希，31 个文件反向还原结果。
- `/workspace/scratch/fdc058a0fe5c/round3-display-validation.json`：格式边界、库存和定向夹具结果。
- `/workspace/scratch/fdc058a0fe5c/round3-display-before.json`：转换前受检文件快照。
- `/workspace/scratch/fdc058a0fe5c/round3-math-before-en.json`、`round3-math-after-en.json`、`round3-math-before-cn.json`、`round3-math-after-cn.json`：转换前后的数学检查。
- `/workspace/scratch/fdc058a0fe5c/round3-integrity-before.json`、`round3-integrity-after.json`：转换前后的完整性检查。
