# 大语言模型的成对判断：从文本排序到情感分析

一位老师要从 200 篇文章中挑出 20 篇，给刚开始读英文的学生做第一批读物。让大语言模型一次看完 200 篇并不方便，可以每次只给它两篇，问一句“哪篇更容易读懂？”把许多次回答合在一起，就能估计每篇文章应排在什么位置。

**如果两个模型都与老师有 60% 的选择相同，最后给出的书单会一样好吗？**

一篇入门短文和一篇专业论文，通常很容易区分。两篇程度相似的短文，老师自己也可能犹豫。无论在哪一对上选了不同答案，一致率都只扣一次。这个项目研究这些分歧落在哪里，以及它们会改变哪些文章或视频片段入选。

[Guo9432X](https://github.com/Guo9432X) · 自然语言处理课程研究项目 · 完成日期为 2026年12月31日

## 从一次选择到一份书单

论文把负责比较两篇文章的模型称为“裁判”。为了只改变分歧的位置，模拟实验让数字代表文章的易读程度。每轮取 4,000 对，先按概率生成一份读者选择，再从它生成两份不同的判断记录。模拟程序不需要调用大语言模型。

- **固定翻转**会挑出 1,600 对，一律改选另一篇。
- **盲区猜测**会挑出 3,200 对，独立随机选一篇，平均约有一半与读者不同。

程序里的 q 是均匀抽取的名额比例，剩余位置优先分给难以区分的文章对。低 q 表示分歧更集中在难分先后的文章之间。下表用 Spearman 秩相关比较两份书单，将同一篇文章在两份名单中的名次配对计算，越接近 1 表示次序越接近。

| 本机运行条件 | 分歧偏向难分的文章对（q=0.10） | 分歧较分散（q=0.85） | 两端差值 |
|---|---:|---:|---:|
| 固定翻转，一致率 60% | 0.7831 | 0.5478 | 0.2353 |
| 盲区猜测，期望一致率 60% | 0.6810 | 0.5369 | 0.1441 |
| 固定翻转，读者总选更易读的一篇 | 0.8913 | 0.7068 | 0.1845 |
| 固定翻转，文章强度均匀分布 | 0.8256 | 0.5803 | 0.2453 |
| 固定翻转，一致率 80% | 0.9117 | 0.8836 | 0.0281 |

每种条件均运行六档 q，每档 200 轮。上表显示两端，差值在舍入前计算。默认实验把分歧集中在难题上时，整体排名更接近读者。提高一致率后，这个优势缩小了。

## 如果只读前二十篇

下面是固定翻转组第 92 轮的同一份模型排名。三个面板分别用原读者、另一次独立抽取的判断和预先设定的强度作参照。每个点代表一篇模拟文章，离对角线越近，两份排名越接近。

![第 92 轮中同一份模型排名与三份参照的逐篇对照](plots/reference.png)

高亮的 84 号文章在预设排名中恰好排第 20。低 q 的模型把它排在第 59，高 q 的模型把它排在第 20。虽然低 q 的整体排名更准，这一轮它只找回 9 篇，高 q 找回了 10 篇。

![两种方法在各轮多找回多少篇，橙色短柱表示低 q 反而找回更少](plots/head.png)

固定翻转的 200 轮中，低 q 有 199 轮找回得更多。那根落在零左边的橙色短柱，正是第 92 轮。[查看逐篇名次](evidence/case_ranks.csv) · [查看前八对选择](evidence/case_pairs.csv)

## 从文章到中文股评视频

个人项目 ReplayMSA 的任务是从每条视频里最多挑一段，在有限的播放时间内让审阅者看到尽可能多含负面表达的来源。即便同一个视频里的两段都表达负面情感，改选较长的一段，也可能让别的视频放不进清单。

![手工算例中，10 秒与 12 秒的播放上限改变了来源 B 能否入选](plots/swap.png)

左图只有 10 秒。A 从 4 秒换成 6 秒，余下的时间放不下 B。右图有 12 秒，B 可以保留。这是一个可运行的合成算例。历史训练集上的换序计数另存于 [review/counts.json](review/counts.json)，两类结果分开核验。

## 文件在哪里

| 路径 | 用途 |
|---|---|
| [simulation/](simulation/) | 论文作者的两个模拟入口、共用的 btsim 拟合与抽样程序、原 MIT 许可 |
| [simulation/results/](simulation/results/) | 两组默认实验和三组补充实验的参数、完整数值、主图与补充图 |
| [evidence/](evidence/) | 默认复现对照、逐轮差值、案例明细和论文印刷表值的复算结果 |
| [plots/](plots/) | 课程报告的统计图和合成算例图 |
| [review/](review/) | 个人项目聚合计数、教学用选段程序、穷举测试 |
| [sensitivity.py](sensitivity.py) · [matched.py](matched.py) | 更换参照、前二十名检验和固定每轮分歧数 |
| [case_study.py](case_study.py) · [published.py](published.py) | 重建第 92 轮和复算论文两套语料的汇总数据 |
| [figures.py](figures.py) · [verify.py](verify.py) | 绘制统计图及核验数值 |

## 研究范围和出处

研究对象是 Bruno Brocai 与 Maria Becker 的 EMNLP 2026 主会论文 [Pair Difficulty Matters](https://aclanthology.org/2026.emnlp-main.2676/)。[作者代码固定版本](https://github.com/brunobrocai/PairDifficulty/tree/87c94a2c5473bc03e83a8a9237fe88f411b3e4d9) 中的模拟程序用于复现论文图 1、图 2 和原论文附录 C 的补充条件。第 5 节的真实模型实验只用印刷表值做二次分析，没有重新调用六个模型。更换参照、配平、前二十名和视频清单分析是本项目的扩展。


## 运行

已在 Python 3.12.10 上验证。建议使用单独的虚拟环境，在仓库根目录依次执行。安装依赖后可离线运行，无需 GPU、API 密钥或外部数据集。保留 Python 的默认断言设置，运行将覆盖同名结果文件。

```sh
python -m pip install -r requirements.txt
python simulation/human_calibrated_judges.py
python simulation/blind_zone_judges.py
python simulation/human_calibrated_judges.py --human deterministic
python simulation/human_calibrated_judges.py --population uniform
python simulation/human_calibrated_judges.py --disagree 0.2 --tag agr80
python sensitivity.py
python case_study.py
python matched.py
python published.py
python review/audit.py
python verify.py
```

仓库已包含结果。只复核汇总值时，可直接运行最后两条命令。verify.py 对默认数值的容差为 1e-10，跨环境出现数值差异时先检查依赖版本。不同系统的绘图字体可能不同。

可选运行 `python figures.py`，将图 2 和图 7 至图 11 重绘到 plots 目录。需安装微软雅黑、思源黑体 Noto Sans CJK SC、黑体或苹方中的任一字体。图 11 是手工算例的预算示意。

## 结果字段与复核方法

| 问题 | 文件与读取方法 |
| --- | --- |
| 本机重跑是否得到相同的曲线？ | simulation/results 中的五份 settings JSON 和十张 PNG。evidence/reference.csv 是前次本机运行的 12 个对照点，包含完整精度的相关、标准误和首末区间分歧率。 |
| 相同分歧数下差距还剩多少？ | evidence/matched.csv 保留每轮配平前的分歧数和两次秩相关。matched_summary.csv 的 matched 是配平后的两端差，change 是该差值相对原差值的变化。 |
| 换个参照还成立吗？ | evidence/paired.csv 共 800 行。human 为原读者排名，independent 为相同项目和比较对下独立重抽标签所得排名，latent 为潜在强度排名。前三项均记录与裁判的秩相关。top20 为潜在前二十名的召回率，agreement 为逐对一致率。 |
| 哪一轮整体更准却漏选更多？ | 在 paired.csv 选 run=91 且 arm=flip。两行的 top20 乘以 20，低 q 找回 9 项，高 q 找回 10 项。 |
| 差异有多稳定？ | evidence/contrasts.csv 中每轮用 q=0.10 减 q=0.85，按 200 个差值计算均值与配对 t 区间。wins 与 ties 分别计正差、零差轮数。区间衡量模拟均值的精度。 |
| 如何核对分语料结果？ | evidence/published.csv 摘录论文表 1 的印刷值。subgroups.csv 的 excluded=none 行为全样本，其余行每次去掉一个模型。并列取平均秩。舍入值不能恢复作者未舍入的次序。 |
| 个人科研项目能核对到哪一步？ | review/counts.json 是训练集技术补表的分组计数。real、text、wrong 分别表示真实音视频、纯文本和错配音视频。audit.py 重算分母、验证合成算例，并对 500 个随机小实例穷举核对。 |

case_pairs.csv 用 1 表示选左、0 表示选右。case_ranks.csv 的 item_id 从 0 开始，名次从 1 开始。两组每轮都抽 200 个项目和 4,000 对比较，默认种子为 0。扩展沿用相同轮次，另用以 71 和 45 开头的种子序列分别处理重抽和配平。

## 限时清单算例

公开的 review/planner.py 是单独编写的教学实现，仅面向至多 5 个来源、20 个片段的小算例。它对每次禁用重新求解，按总分最高、再按总时长最短选择清单。原研究求解器和完整实验流程保留在本地。教学实现按来源分组，每个来源至多入选一个片段。输入为 JSON 数组，每条记录含字符串 source、全局唯一字符串 clip、正整数时长 ms 和 0 至 10⁹ 的整数 score。score 除以 10⁹ 即预测分数。求解器不读取情感标签。下列数据为手工构造。

```json
[
  {"source":"A","clip":"short","ms":4000,"score":900000000},
  {"source":"A","clip":"long","ms":6000,"score":550000000},
  {"source":"B","clip":"other","ms":6000,"score":300000000}
]
```

将示例保存为 input.json，执行 `python review/planner.py input.json output.json --budget-ms 10000`。输出文件须为新文件。交换 A 的两个分数后，10 秒预算内只能选 A 长段才能达到最高总分。12 秒预算还能容纳 B。该反例只说明机制可能发生。

## 权利与数据范围

> 原创部分保留所有权利，供查阅和本地学术核验。引用请注明 [Guo9432X / Pairwise-Judgment-Audit](https://github.com/Guo9432X/Pairwise-Judgment-Audit) 和提交版本。不得冒名提交。上游程序沿用原 MIT 许可。

原创材料的使用范围见 [LICENSE](LICENSE)。数据集、视频、转写、逐条模型回执、个人身份信息及未公开研究材料均不在仓库中。聚合计数支持复算比例，无法据此重新生成历史模型判断。
