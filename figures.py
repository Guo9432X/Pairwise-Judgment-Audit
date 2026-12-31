"""Optional charts for report figures 2, 7, 8, 9, 10 and 11. The swap is synthetic."""

from pathlib import Path
import csv, json, math


import numpy as np
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt

root = Path(__file__).resolve().parent
w = root / "plots"
w.mkdir(exist_ok=True)
navy = "#203952"
teal = "#007973"
orange = "#B74922"
gray = "#526477"
light = "#D8E3E7"
from matplotlib.font_manager import fontManager

installed = {f.name for f in fontManager.ttflist}
font = next(
    (
        name
        for name in ["Microsoft YaHei", "Noto Sans CJK SC", "SimHei", "PingFang SC"]
        if name in installed
    ),
    None,
)
if not font:
    raise SystemExit(
        "Install Microsoft YaHei, Noto Sans CJK SC, SimHei or PingFang SC to render Chinese labels."
    )
mpl.rcParams.update(
    {
        "font.family": font,
        "font.size": 11,
        "axes.unicode_minus": False,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.edgecolor": light,
        "axes.labelcolor": navy,
        "text.color": navy,
        "ytick.color": gray,
        "xtick.color": gray,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
    }
)


def export(fig, n):
    fig.savefig(w / (n + ".png"), dpi=320, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)


fig, ax = plt.subplots(figsize=(6.4, 2.35))
x = np.linspace(-4, 4, 200)
ax.plot(x, 1 / (1 + np.exp(-x)), color=navy, lw=2.3)
ax.set(
    xticks=range(-4, 5),
    yticks=[0, 0.25, 0.5, 0.75, 1],
    ylim=(0, 1.05),
    xlim=(-4, 4),
    xlabel="强度差 Δ",
    ylabel="左侧文本胜出的概率",
)
ax.grid(axis="y", color=light, lw=0.7)
for x, c, xy in [(0.1, teal, (-2.8, 0.68)), (2, orange, (-0.65, 0.98))]:
    y = 1 / (1 + math.exp(-x))
    ax.plot(x, y, "o", color=c, ms=7)
    ax.annotate(
        f"Δ = {x}，{y:.1%}",
        (x, y),
        xy,
        arrowprops=dict(arrowstyle="-", color=c),
        color=c,
    )
export(fig, "bt")
a = list(csv.DictReader(open(root / "evidence/contrasts.csv")))
fig, ax = plt.subplots(figsize=(6.3, 2.45))
for j, (arm, col, mark, label) in enumerate(
    [("flip", teal, "o", "固定翻转"), ("coin", orange, "s", "盲区猜测")]
):
    for k, name in enumerate(["human", "independent", "latent"]):
        row = next(r for r in a if r["arm"] == arm and r["metric"] == name)
        v = float(row["delta"])
        y = 2 - k + 0.15 - 0.30 * j
        ax.errorbar(
            v,
            y,
            xerr=v - float(row["lower"]),
            fmt=mark,
            color=col,
            capsize=4,
            ms=6,
            label=label if k == 0 else None,
        )
        ax.text(v + 0.012, y, f"{v:.3f}", va="center", color=col, fontsize=10)
ax.set(
    yticks=[2, 1, 0],
    yticklabels=["原人类排名", "重抽排名", "潜在排名"],
    xlim=(0.10, 0.36),
    ylim=(-0.42, 2.42),
    xlabel="两端平均秩相关之差（低 q 减高 q）",
)
ax.grid(axis="x", color=light)
ax.legend(loc="lower center", bbox_to_anchor=(0.48, 1), ncol=2, frameon=False)
export(fig, "ci")
rows = list(csv.DictReader(open(root / "evidence/paired.csv")))
fig, axs = plt.subplots(1, 2, figsize=(6.7, 2.45), sharey=True)
for ax, arm, title in zip(axs, ["flip", "coin"], ["固定翻转", "盲区猜测"]):
    r = [x for x in rows if x["arm"] == arm]
    v = np.array([float(x["top20"]) for x in r]).reshape(-1, 2)
    diff = np.rint(20 * (v[:, 0] - v[:, 1])).astype(int)

    x, n = np.unique(diff, return_counts=True)
    ax.bar(
        x,
        n,
        width=0.85,
        color=[teal if i > 0 else orange if i < 0 else gray for i in x],
    )
    ax.set(xticks=[-3, 0, 3, 6, 9, 12], xlim=(-4, 15))
    ax.text(
        0.99, 0.98, title, ha="right", transform=ax.transAxes, va="top", fontsize=11
    )
    ax.axvline(0, lw=0.8, color=gray, ls="--")
axs[0].set_ylabel("轮数")
fig.supxlabel("前 20 名中多找回的项目数（低 q 减高 q）", fontsize=11, y=-0.09)
export(fig, "head")
fig, ax = plt.subplots(figsize=(6.3, 2.3))
counts = json.loads((root / "review/counts.json").read_text(encoding="utf-8-sig"))[
    "real"
]
for k, key in enumerate(["同标签", "异标签"]):
    a = counts["翻转_" + key]
    b = sum(v for name, v in counts.items() if name.endswith(key))
    ax.barh(1 - k, b, color="#DCE6EC", height=0.48)
    ax.barh(1 - k, a, color=[teal, orange][k], height=0.48)
    ax.text(
        a / 2, 1 - k, str(a), color="white", va="center", ha="center", fontweight="bold"
    )
    ax.text(b + 2, 1 - k, f"{a}/{b} = {a/b:.2%}", va="center", fontsize=10)
ax.set(
    yticks=[0, 1],
    yticklabels=["异标签", "同标签"],
    xlim=(0, 161),
    xticks=range(0, 141, 20),
    xlabel="片段对数（彩色为严格翻转，浅色为其余）",
)
export(fig, "flips")
fig, axs = plt.subplots(1, 2, figsize=(6.8, 2.35))
for i, ax in enumerate(axs):
    ax.barh(1, 4, color=teal, height=0.48)
    ax.text(2, 1, "A 短", color="white", ha="center", va="center")
    ax.barh(1, 6, left=4, color=navy, height=0.48)
    ax.text(7, 1, "B", color="white", ha="center", va="center")
    ax.barh(0, 6, color=orange, height=0.48)
    ax.text(3, 0, "A 长", color="white", ha="center", va="center")
    if i:
        ax.barh(0, 6, left=6, color=navy, height=0.48)
        ax.text(9, 0, "B", color="white", ha="center", va="center")
    else:
        ax.text(8, 0, "余 4 秒", va="center", ha="center", fontsize=10)
    ax.axvline(10 + 2 * i, color=gray, ls="--")
    ax.set(
        xlim=(0, 12.4),
        xticks=[0, 4, 6, 10, 12],
        yticks=[0, 1],
        yticklabels=["交换后", "交换前"] if not i else [],
        xlabel=f"预算 {10+2*i} 秒",
        ylim=(-0.53, 1.53),
    )
export(fig, "swap")
group = list(csv.DictReader(open(root / "evidence/subgroups.csv")))
fig, axs = plt.subplots(1, 2, figsize=(6.7, 2.45), sharey=True)
for ax, row, title in zip(axs, group[7::7], ["CLEAR", "ASAP 2.0"]):
    vals = [float(row[k]) for k in ["overall", "close", "far"]]
    ax.barh([2, 1, 0], vals, color=[navy, orange, teal], height=0.53)
    for k, v in enumerate(vals):
        ax.text(v + 0.028, 2 - k, f"{v:.3f}", va="center", color=navy)
    ax.set(
        xticks=[0, 0.5, 1],
        xlim=(0, 1.35),
        yticks=[2, 1, 0],
        yticklabels=["整体", "近对", "远对"],
    )
    ax.set_title(title, fontsize=11, color=navy)
    ax.grid(axis="x", color=light, zorder=-5)
    ax.set_axisbelow(True)
fig.supxlabel("换序一致性与排序表现的秩相关", fontsize=11, y=-0.09)
export(fig, "subgroups")
