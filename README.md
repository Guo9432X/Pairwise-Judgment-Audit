# 大语言模型的成对判断：从文本排序到情感分析

[Guo9432X](https://github.com/Guo9432X) · 自然语言处理课程研究项目 · 完成日期为 2026年12月31日

> 原创部分保留所有权利，供查阅和本地学术核验。引用请注明 [Guo9432X / Pairwise-Judgment-Audit](https://github.com/Guo9432X/Pairwise-Judgment-Audit) 和提交版本。不得冒名提交。上游程序沿用原 MIT 许可。

两位裁判都同意模拟人类 60% 的选择，它们恢复出的排序会相差多远？在固定翻转实验中，平均 Spearman 秩相关从 0.7831 降至 0.5478。这里复现的是论文第 4 节图 1 与附录 C 图 2 的两组受控模拟。

- 论文为 Bruno Brocai 与 Maria Becker 的 [Pair Difficulty Matters: Rethinking Pairwise LLM-as-a-Judge Evaluation and Consistency](https://aclanthology.org/2026.emnlp-main.2676/)，EMNLP 2026 主会。
- [PairDifficulty 固定版本](https://github.com/brunobrocai/PairDifficulty/tree/87c94a2c5473bc03e83a8a9237fe88f411b3e4d9) 提供 simulation 目录中的模拟程序。原许可见 [simulation/LICENSE](simulation/LICENSE)。
- 本项目扩展包括固定盲区配平、重抽人类参照、潜在排序与前二十名检查、论文印刷表值的分组分析，以及个人项目 ReplayMSA 的聚合数据核算与合成反例。未重新调用论文中的六个语言模型。

![不同参照下的排序相关差值及配对区间](plots/ci.png)

## 运行

已在 Python 3.12.10 上验证。建议使用单独的虚拟环境，在仓库根目录依次执行。安装依赖后可离线运行，无需 GPU、API 密钥或外部数据集。保留 Python 的默认断言设置，运行将覆盖同名结果文件。

```sh
python -m pip install -r requirements.txt
python simulation/human_calibrated_judges.py
python simulation/blind_zone_judges.py
python sensitivity.py
python matched.py
python published.py
python review/audit.py
python verify.py
```

仓库已包含结果。只复核汇总值时，可直接运行最后两条命令。verify.py 对默认数值的容差为 1e-10，跨环境出现数值差异时先检查依赖版本。不同系统的绘图字体可能不同。

可选运行 `python figures.py`，将图 2 和图 7 至图 11 重绘到 plots 目录。需安装微软雅黑、思源黑体 Noto Sans CJK SC、黑体或苹方中的任一字体。图 11 是手工算例的预算示意。

## 从问题定位证据

| 问题 | 文件与读取方法 |
| --- | --- |
| 本机重跑是否得到相同的曲线？ | simulation/results 中的两份 settings JSON 和四张 PNG。evidence/reference.csv 是前次本机运行的 12 个对照点，包含完整精度的相关、标准误和首末区间分歧率。 |
| 相同分歧数下差距还剩多少？ | evidence/matched.csv 保留每轮配平前的分歧数和两次秩相关。matched_summary.csv 的 matched 是配平后的两端差，change 是该差值相对原差值的变化。 |
| 换个参照还成立吗？ | evidence/paired.csv 共 800 行。human 为原人类排名，independent 为相同项目和比较对下独立重抽标签所得排名，latent 为潜在强度排名。前三项均记录与裁判的秩相关。top20 为潜在前二十名的召回率，agreement 为逐对一致率。 |
| 哪一轮整体更准却漏选更多？ | 在 paired.csv 选 run=91 且 arm=flip。两行的 top20 乘以 20，低 q 找回 9 项，高 q 找回 10 项。 |
| 差异有多稳定？ | evidence/contrasts.csv 中每轮用 q=0.10 减 q=0.85，按 200 个差值计算均值与配对 t 区间。wins 与 ties 分别计正差、零差轮数。区间衡量模拟均值的精度。 |
| 如何核对分语料结果？ | evidence/published.csv 摘录论文表 1 的印刷值。subgroups.csv 的 excluded=none 行为全样本，其余行每次去掉一个模型。并列取平均秩。舍入值不能恢复作者未舍入的次序。 |
| 个人科研项目能核对到哪一步？ | review/counts.json 是训练集技术补表的分组计数。real、text、wrong 分别表示真实音视频、纯文本和错配音视频。audit.py 重算分母、验证合成算例，并对 500 个随机小实例穷举核对。 |

作者代码中的 q 控制均匀抽取的名额比例，剩余位置按 2^(-3|Δ|) 加权抽取。固定翻转组 flip 每轮翻转 1,600 对。盲区组 coin 在 3,200 个位置随机猜测。两组每轮都抽 200 个项目和 4,000 对比较，默认种子为 0。扩展沿用相同轮次，另用以 71 和 45 开头的种子序列分别处理重抽和配平。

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

原创材料的使用范围见 [LICENSE](LICENSE)。数据集、视频、转写、逐条模型回执、个人身份信息及未公开研究材料均不在仓库中。聚合计数支持复算比例，无法据此重新生成历史模型判断。
