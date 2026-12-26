# 中文版的术语与翻译经验

这份文档记录补充教材中文版怎样选术语、怎样改翻译腔，供后续修改和其他中英双语技术写作参考。术语的完整中英对照见[附录 A.7](cn/appendices/notation-and-glossary.md)，这里主要讲**为什么这样选**。

网上的用法查于 2026 年 12 月。这个领域的叫法变得很快，过一段时间应当重新查。

*This file records how terms were chosen for the Chinese edition. It is written in Chinese; the bilingual glossary is in [Appendix A.7](en/appendices/notation-and-glossary.md).*

## 1. 选词的原则

1. **以做训练的人平时怎么写为准。** 先看国内大厂的中文文档和技术博客，再看从业者的解读文章。教材只作旁证，因为不少译名在实际工作中没人用。
2. **没有公认译名，就用英文。** 首次出现时用括号说明意思，之后直接写英文。硬造一个译名，读者还得先猜它对应哪个英文词。
3. **能说白话，就不用术语。** 数学词只留在定义、定理和推导的条件里，叙述部分说清楚发生了什么。
4. **同一个概念只用一个词，同一个词只指一个概念。** 避不开时写全称。
5. **别名尽量附出处。** “也译作某某”最好能指到一篇真实的文章；确实见过、暂时没有留存链接的，列在第 6 节。

## 2. 术语取舍

“网上的写法”一列给出查到的例子。它只说明有人这样写，不代表唯一或官方的译法。

### 2.1 直接用英文

| 术语 | 首次出现时的说明 | 网上的写法 |
|---|---|---|
| prompt | 提示，即给模型的输入 | 解读文章多直接写 prompt，如 [DeepSeek-V4 解读](https://zhuanlan.zhihu.com/p/2031132960632599659)。“提示”在中文里还能作动词，容易误读 |
| rollout | 采样，也指采到的轨迹 | [slime](https://github.com/THUDM/slime/blob/main/README_zh.md)、[MiniMax Forge](https://www.minimax.cn/blog/forge-scalable-agent-rl) 都保留英文 |
| on-policy、off-policy | 同策略、异策略 | 多直接写英文，如[这篇](https://zhuanlan.zhihu.com/p/2024520001596454677)。不要译成“在线策略、离线策略”，会与 online、offline 混淆 |
| on-policy distillation（OPD） | 同策略蒸馏 | 多写英文或 OPD，如[这篇](https://zhuanlan.zhihu.com/p/2034060153444623020)；也有[同策略跨阶段蒸馏](https://www.cnblogs.com/zh24/p/19881534)、[在线策略蒸馏](https://zhuanlan.zhihu.com/p/2034772163744487047) |
| chosen、rejected | 更受偏好的回答、较差的回答 | 直接当名词用，如[这篇](https://zhuanlan.zhihu.com/p/30274484125)和[这篇](https://arganzheng.life/offline-rl-dpo-and-its-family.html)；[腾讯云百科](https://cloud.tencent.com/developer/techpedia/2717)译作“被选响应、被拒响应” |
| reward hacking | 常译作奖励黑客或奖励作弊，也就是钻奖励的空子 | [奖励黑客](https://36kr.com/p/3224292975181188)、[奖励作弊](https://ai.codefather.cn/news/1992813085345193986)都有。行文里可说“作弊、钻空子” |
| rubric | 评分细则，其中一条叫“一条准则” | [蚂蚁与浙大工作的解读](https://zhuanlan.zhihu.com/p/1943499787384095429)、[小红书与复旦工作的报道](https://finance.sina.com.cn/tech/roll/2026-10-19/doc-inivtchv7550851.shtml)都写作“评分细则” |
| harness | 智能体的脚手架，即包在模型外面的整套运行程序 | [驾驭层](https://developer.aliyun.com/article/1740694)、[运行框架](https://gitcode.csdn.net/6a0c2d76662f9a54cb75a9d4.html)都有；MiniMax Forge 博客把 scaffold 写作“脚手架” |
| inoculation prompting | 训练时言明允许钻空子；有人译作免疫提示或接种提示 | [免疫提示](https://ai.codefather.cn/news/1992813085345193986)、[接种提示](https://www.mlpod.com/1283.html)、[接种提示词](https://www.donews.com/news/detail/4/6270641.html) |
| checkpoint | 训练中存下来的模型 | [slime 中文文档](https://thudm.github.io/slime/zh/get_started/quick_start.html)直接写英文。能说“旧版模型、存下的模型”时更好 |
| partial rollout、scaling law、mini-batch、one-hot、logit | 视需要说明 | scaling law 正文用英文，也有人译作[扩展规律](https://hao-yiwen.github.io/yiwen-blog-website/en/docs/ai/deployment/scaling-law) |

### 2.2 用中文

| 英文 | 本书写法 | 网上的写法 |
|---|---|---|
| training–inference mismatch | 训推不一致 | [SWIFT 中文文档](https://swift.readthedocs.io/zh-cn/latest/Instruction/GRPO/AdvancedResearch/router_replay.html)和[多篇知乎文章](https://zhuanlan.zhihu.com/p/1980312064305169845)的通行叫法 |
| sampler / learner | 推理侧、训练侧 | [这篇](https://zhuanlan.zhihu.com/p/2062125803085860914)。说软件时写“推理引擎、训练引擎” |
| routing replay | 路由回放 | SWIFT 中文文档（同上） |
| speculative decoding | 投机解码（也叫推测解码） | MiniMax Forge 博客 |
| truncated importance sampling | 截断重要性采样（TIS） | [这篇](https://zhuanlan.zhihu.com/p/1968631191734326085) |
| importance ratio | 概率比（也叫重要性比率，代码里常写作 ratio） | [Qwen 的 GSPO 中文博客](https://qwenlm.github.io/zh/blog/gspo/)写“重要性比率”。本书用“概率比”，好与整条轨迹的“重要性权重”分开 |
| advantage、clip | 优势、裁剪 | Qwen 的 GSPO 中文博客 |
| judge model | 裁判模型 | [阿里云百炼](https://help.aliyun.com/zh/model-studio/evaluation-metrics)写“裁判模型”，[阿里云 PAI](https://help.aliyun.com/zh/pai/judge-model/) 写“裁判员模型” |
| orchestrator / subagent | 编排器、子智能体 | Kimi K2.5 的解读多这样写，如[这篇](https://zhuanlan.zhihu.com/p/2001380836981892734)；也有人写“协调器” |
| reasoning effort | 推理强度 | [Kimi 文档](https://platform.kimi.com/docs/guide/use-reasoning-effort.md)写“推理强度”，[DeepSeek 文档](https://api-docs.deepseek.com/zh-cn/guides/thinking_mode/)写“思考强度” |
| prompt injection | 提示注入 | [OpenAI 中文站](https://openai.com/zh-Hans-CN/index/prompt-injections/)写“提示注入”，[腾讯云](https://cloud.tencent.com/developer/techpedia/2704)写“提示词注入” |
| staleness | 陈旧度，叙述里多说“数据旧了几个版本” | [AReaL 论文的中译](https://gitcode.csdn.net/69f608a70a2f6a37c5a7799f.html) |
| entropy collapse | 熵坍缩 | [熵坍缩](https://www.cnblogs.com/Big-Yellow/p/19662616)、[熵崩溃](https://zhuanlan.zhihu.com/p/1895869673708442702)、[熵坍塌](https://zhuanlan.zhihu.com/p/2004685796012212997)都有，没有定论 |
| weight sync、verifier | 权重同步、验证器 | slime 中文 README |
| long-horizon、credit assignment | 长时程、信用分配 | “长时程”见 MiniMax Forge 博客，“信用分配”见[这篇](https://zhuanlan.zhihu.com/p/2002392183882396442) |

### 2.3 尽量说成白话

| 术语 | 只在哪里保留 | 其余地方怎么说 |
|---|---|---|
| 支撑集（support） | 推导的条件 | 写得出哪些回答、采不采得到、概率是不是大于零 |
| 不动点（fixed point） | V-trace 和博弈的定理 | 最终收敛到哪个价值函数、更新后不再变的点 |
| 估计量（estimator） | 定义处 | 估计、梯度估计 |
| 时域（horizon） | “有限时域”第一次出现时 | 步数上限 |
| 步级、轮级 | 不用 | 每一步的、按轮计算的 |

“支撑集”在离线强化学习的文章里[有人用](https://cloud.tencent.com/developer/article/2119884)，但在讲大模型训练的文章里很少见到。

## 3. 怎样改掉翻译腔

先不看英文，把中文从头读一遍。凡是要在脑子里翻回英文才懂的句子，就重写，而不是换个词。下面的例子都来自本书的实际修改。

| 毛病 | 改前 | 改后 |
|---|---|---|
| 抽象名词作主语 | 截断是长度预算决定的，模型并没有选择停止 | 截断是因为长度预算用完了，并不是模型自己选择停止 |
| 术语代替说明 | 筛选跳不出旧策略的支撑集 | 筛选只能从旧策略写得出来的回答里挑 |
| 名词堆叠 | 找到成功回答与获得混合组 | 采到成功的回答，与采到有对有错的组 |
| 照搬英文句式 | 能否通过比较直接更新策略？ | 能不能直接用比较数据更新策略？ |
| 照搬英文搭配 | 监督约束 | 加一项 SFT 损失 |
| 主语不清 | 只看训练奖励不足以判断 | 只看训练奖励，分不清是哪一种情况 |
| 条件后置、句子断碎 | 事实它看不到，也就证实不了 | 不能证实它看不到的事实 |
| 书面虚词过多 | 如何更新较早的查询决策 | 怎样更新前面的查询决策 |

还有几条经验：

- **先说问题，再说办法。** 代价要紧时才说，不必每介绍一种做法都用“代价是”收尾。
- **设问不要密。** 一个小节至多留一个真正推动内容的问题，其余改成陈述。
- **不要防御性写作。** 删去“仅作示意”“还要看具体情况”这类句子，能下结论就下结论。
- **主语用“我们、模型、策略、推理侧”。** 少用“这一性质”“该方法的成立”。
- **引公式用“设……为……，其中……”。** 公式前后各用一两句话交代来意。
- **不要改过头。** 俏皮话、口号和四字词堆砌，同样不像讲义。已经通顺的句子不动。
- **英文词不要太密。** 一句里超过三个英文词，就把能用中文的换回中文。

## 4. 容易出错的地方

- **不能全局替换。** “提示”换成 prompt，会把“这提示我们……”也换掉；“重放”换成“回放”，会碰到“人工重放命令”。每一处都要读通。
- **注意一词两义。**
  - “推理”既指 reasoning 也指 inference：推理模型、推理强度是前者，推理侧、推理引擎是后者，靠搭配区分。
  - “回放”既指回放旧的成功轨迹，也指路由回放：两者同时出现时写全称。
  - “裁剪”限制数值大小；“截断”既指回答提前中断，也用于截断重要性采样。
  - “蒸馏”前面的 on-policy 与 online 不是一回事。
- **没查证就定词，往往要返工。** 本书最初用“编排器”，后来凭感觉改成“主智能体”，查了网上的用法又改回“编排器”。先查再改，可以省掉一轮。
- **润色会悄悄改变意思。** 条件、限定词、语气强弱最容易丢。改完要逐段对照英文，数字、公式和引用编号再用脚本比对一遍。
- **改了标题，要同步目录、正文互引、附录和图里的文字。**
- **伪代码、表格和流程图里的中文也要改。** 它们最容易漏。

## 5. 修改流程

1. 列出待定的词，逐个搜索中文文档和博客，记下链接。
2. 按第 1 节的原则定下写法，写进附录 A.7；中英两版的表同时改。
3. 逐章修改，每处都读通上下文。
4. 换一个没改过这一章的人通读中文，再对照英文核对意思。
5. 重新生成 `BOOK.md`，在 `LLM-RL-Supplement/` 下运行检查：

```bash
python3 scripts/build_reading_edition.py --language cn --output cn/BOOK.md --revision main
python3 scripts/build_reading_edition.py --language en --output en/BOOK.md --revision main
python3 scripts/check_chinese_sync.py
python3 scripts/check_markdown_tables.py
python3 scripts/check_chapter_examples.py
```

查旧词有没有漏改：

```bash
grep -rnE "奖励投机|评分准则|评判模型|采样端|训练端|路由重放|运行框架" cn/chapters cn/appendices
```

命中不一定是错，例如附录 A.7 会把“运行框架”列为别名。

## 6. 还没有定论的词

| 英文 | 目前的写法 | 说明 |
|---|---|---|
| misalignment | 不对齐 | 网上有[错位](https://www.donews.com/news/detail/4/6270641.html)、[失调](https://news.qq.com/rain/a/20251123A00L9D00)、[非对齐](https://www.mlpod.com/1283.html)，很不统一 |
| entropy collapse | 熵坍缩 | 坍缩、崩溃、坍塌都常见 |
| scaling law | scaling law | “缩放定律”没有找到大厂文档作依据，别名只写有出处的“扩展规律” |
| sycophancy | 谄媚 | 没有留存可靠的出处，也有人说“迎合” |
| abstention | 弃答 | 按意思定的，没有留存出处 |
| co-located / disaggregated | 共置、分离部署 | 按意思定的，没有留存出处 |
| rollout、partial rollout | rollout、partial rollout | 别名“展开”“部分展开、部分回滚、部分滚动”没有留存出处 |
| on-policy / off-policy | 直接用英文 | 别名“同轨策略、离轨策略”没有留存出处 |
| support | 支撑集 | 别名“支持集”没有留存出处 |
| reward hacking | reward hacking | 别名“奖励操纵”没有留存出处 |

如果你所在的团队有更通行的叫法，欢迎提 issue，最好附上使用这个叫法的链接。
