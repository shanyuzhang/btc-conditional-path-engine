"""所有图的画法和样式。只画，不算。"""
from __future__ import annotations

from pathlib import Path

import matplotlib
import matplotlib.dates

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.ticker import FuncFormatter, MaxNLocator, MultipleLocator, PercentFormatter  # noqa: E402

INK, BASE, GRID, MUTED = "#1b3f45", "#9aa0a6", "#e6e9e8", "#5f6b6d"
UP, DOWN, NEITHER = "#2a78d6", "#eb6834", "#c4c8cb"
NEG = "#b23b3b"          # 只用于"区间整体在 0 左边"和拒报提示
LABEL_ZH = {"up_first": "上先到", "down_first": "下先到", "neither": "都没到", "same_day_both": "同日双触"}
CLASS_STYLE = {           # 结局 → (颜色, 实心?)
    "up_first": (UP, True), "down_first": (DOWN, True),
    "neither": (NEITHER, True), "same_day_both": ("#000000", False),
}

def _register_songti(cache=Path(__file__).parent / "out" / ".fontcache"):
    """macOS 的宋体装在一个 .ttc 合集里，matplotlib 只认到其中的 Black（特粗）字重。
    这里把常规体和粗体单独取出来注册；没有这个文件（非 macOS）时退回系统默认中文字体。"""
    ttc = Path("/System/Library/Fonts/Supplemental/Songti.ttc")
    if not ttc.exists():
        return
    from fontTools.ttLib import TTCollection
    cache.mkdir(parents=True, exist_ok=True)
    fonts = None
    for idx, name in [(6, "SongtiSC-Regular.ttf"), (1, "SongtiSC-Bold.ttf")]:   # 合集里第 6 个常规、第 1 个粗体
        out = cache / name
        if not out.exists():
            fonts = fonts or TTCollection(str(ttc)).fonts
            fonts[idx].save(str(out))
        matplotlib.font_manager.fontManager.addfont(str(out))


import matplotlib.font_manager  # noqa: E402

_register_songti()
plt.rcParams.update({
    "font.family": ["Songti SC", "Hiragino Sans GB", "Arial Unicode MS"],
    "axes.unicode_minus": False,
    "font.size": 10.5, "axes.titlesize": 11.5, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "axes.edgecolor": MUTED, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "legend.frameon": False, "legend.fontsize": 9.5,
    "figure.facecolor": "white", "savefig.dpi": 150, "savefig.bbox": "tight",
})
PCT = PercentFormatter(1.0, decimals=0)
PCT_SIGNED = FuncFormatter(lambda v, _: f"{v:+.0%}" if abs(v) > 1e-9 else "0")
DASH = (0, (4, 3))


def save(fig, path, svg: bool = False) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    if svg:
        fig.savefig(path.with_suffix(".svg"))
    plt.close(fig)


# =============================================================== A. 单次查询

def query_figure(r):
    """engine.Result → 四格图（A3 一格里再分左右两个小图）。"""
    fig = plt.figure(figsize=(12.5, 8.8))
    gs = fig.add_gridspec(2, 2, hspace=0.45, wspace=0.22)
    _outcome_panel(fig.add_subplot(gs[0, 0]), r)
    _path_panel(fig.add_subplot(gs[0, 1]), r)
    sub = gs[1, 0].subgridspec(1, 2, wspace=0.08)
    ax_mfe = fig.add_subplot(sub[0])
    _excursion_panel(ax_mfe, fig.add_subplot(sub[1], sharey=ax_mfe), r)
    _timeline_panel(fig.add_subplot(gs[1, 1]), r)
    head = (f"BTC {r.date.date()}   未来 {r.H} 天   上 +{r.X:.0%} / 下 −{r.Y:.0%}   "
            f"相似日 N={len(r.analogues)}，有效季度≈{r.eff_periods:.1f}")
    fig.suptitle(head, x=0.06, ha="left", fontsize=13.5, fontweight="bold")
    if r.flags:
        fig.text(0.06, 0.935, "  ".join(r.flags), color=NEG, fontsize=9)
    return fig


def _outcome_panel(ax, r):
    """A1 四类结局的概率，对照 base rate。拒报时只给计数。"""
    labels = list(LABEL_ZH)[::-1]                   # 从上到下：上先到、下先到、都没到、同日双触
    for i, lab in enumerate(labels):
        row, base = r.table.loc[lab], r.base_table.loc[lab]
        color, filled = CLASS_STYLE[lab]
        ax.plot(base.prob, i, marker="|", ms=18, mew=2.5, color=BASE)
        if r.reliable:
            ax.plot([row.ci_lo, row.ci_hi], [i, i], color=color if filled else INK, lw=2.5, alpha=.45,
                    solid_capstyle="round")
            ax.plot(row.prob, i, "o", ms=9, mfc=color if filled else "white", mec=color if filled else INK, mew=2)
        txt = (f"{int(row['count'])}/{len(r.analogues)} = {row.prob:.0%}" if r.reliable
               else f"{int(row['count'])} 个") + f"   平常 {base.prob:.0%}"
        ax.annotate(txt, (1.0, i), xycoords=("axes fraction", "data"), xytext=(-4, 7),
                    textcoords="offset points", ha="right", fontsize=9.5, color=INK)
    ax.set_yticks(range(len(labels)), [LABEL_ZH[l] for l in labels])
    ax.set_ylim(-0.6, len(labels) - 0.3)
    ax.set_xlim(0, 1)
    ax.xaxis.set_major_formatter(PCT)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("概率（点 = 相似日，线 = 95% 区间，灰竖线 = base rate）")
    if r.reliable:
        u, d = r.table["prob"], r.base_table["prob"]
        ax.set_title(f"上先到 {u.up_first:.0%}（平常 {d.up_first:.0%}），下先到 {u.down_first:.0%}（平常 {d.down_first:.0%}）")
    else:
        ax.set_title("相似日不足：只给计数，不给概率", color=NEG)


def _path_panel(ax, r):
    """A2 相似日之后的路径（色带），对照全部历史（细虚线）。"""
    days = r.paths.columns.to_numpy()
    q, b = r.paths.quantile([.1, .5, .9]), r.base_band
    ax.fill_between(days, q.loc[.1], q.loc[.9], color=INK, alpha=.16, lw=0, label="相似日 P10–P90")
    ax.plot(days, q.loc[.5], color=INK, lw=2.2, label="相似日 中位数")
    ax.plot(days, b.loc[.5], color=BASE, lw=1.4, ls=DASH, label="全部历史 中位数 / P10 / P90")
    for p in (.1, .9):
        ax.plot(days, b.loc[p], color=BASE, lw=1, ls=DASH)
    ax.axhline(100 * (1 + r.X), color=UP, lw=1, ls=":")
    ax.axhline(100 * (1 - r.Y), color=DOWN, lw=1, ls=":")
    ax.text(days[-1], 100 * (1 + r.X), f" +{r.X:.0%}", color=UP, va="center", fontsize=9)
    ax.text(days[-1], 100 * (1 - r.Y), f" −{r.Y:.0%}", color=DOWN, va="center", fontsize=9)
    ax.set_xlim(0, days[-1])
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.set_xlabel("查询日之后的天数")
    ax.set_ylabel("收盘价（起点 = 100）")
    ax.legend(loc="upper left")
    ax.set_title(f"第 {days[-1]} 天中位数：相似日 {q.loc[.5].iloc[-1] - 100:+.1f}%，"
                 f"全部历史 {b.loc[.5].iloc[-1] - 100:+.1f}%")


def _excursion_panel(ax_mfe, ax_mae, r):
    """A3 左：最大涨幅 MFE；右：最大跌幅 MAE。同一套分箱，超过 P95 的并进最后一格。"""
    a = r.analogues
    top = max(a[["mfe", "mae"]].quantile(.95).max(), r.X, r.Y) * 1.1
    bins = np.linspace(0, top, 15)
    for ax, col, color, line, name in [(ax_mfe, "mfe", UP, r.X, "最大涨幅 MFE"),
                                       (ax_mae, "mae", DOWN, r.Y, "最大跌幅 MAE")]:
        x = a[col].clip(upper=top)
        ax.hist(x, bins=bins, color=color, alpha=.75, edgecolor="white", linewidth=1.5)
        ax.axvline(line, color=MUTED, lw=1, ls=":")
        med = a[col].median()
        ax.axvline(med, color=INK, lw=1.8)
        ax.annotate(f"中位数 {med:.1%}", (med, 1), xycoords=("data", "axes fraction"), xytext=(4, -12),
                    textcoords="offset points", fontsize=9, color=INK)
        ax.set_xlim(0, top)
        ax.xaxis.set_major_formatter(PCT)
        ax.xaxis.set_major_locator(MaxNLocator(4))
        ax.set_xlabel(f"{r.H} 天内{name}")
        ax.grid(axis="x", visible=False)
    ax_mfe.set_ylabel("相似日个数")
    ax_mfe.yaxis.set_major_locator(MaxNLocator(integer=True))
    ax_mae.tick_params(labelleft=False)
    over = int(((a["mfe"] > top) | (a["mae"] > top)).sum())
    ax_mfe.set_title(f"期间最多涨 {a['mfe'].median():.0%}、最多跌 {a['mae'].median():.0%}（中位数）"
                     + (f"；{over} 个极端值并进最后一格" if over else ""))


def _timeline_panel(ax, r):
    """A4 BTC 全历史价格；相似日在底部画成短竖线（rug），查询日用虚线。"""
    h = r.history
    ax.plot(h.index, h.to_numpy(), color=BASE, lw=1)
    d = r.analogues.index
    ax.vlines(d, 0, 0.07, transform=ax.get_xaxis_transform(), color=INK, lw=1.6, label=f"相似日（{len(d)}）")
    ax.axvline(r.date, color=INK, lw=1, ls=":")
    ax.annotate("查询日", (r.date, 0.08), xycoords=("data", "axes fraction"), xytext=(-4, 0),
                textcoords="offset points", ha="right", fontsize=9, color=INK)
    ax.set_yscale("log")
    money = FuncFormatter(lambda v, _: f"{v:,.0f}" if v >= 1 else f"{v:g}")
    ax.yaxis.set_major_formatter(money)
    if h.max() / h.min() < 100:                     # 历史短时 10 的幂次刻度太少，补 2、5 开头的刻度
        ax.yaxis.set_minor_formatter(FuncFormatter(lambda v, _: money(v) if f"{v:.0e}"[0] in "25" else ""))
    lo, hi = ax.get_ylim()
    ax.set_ylim(lo / (hi / lo) ** 0.12, hi)        # 给底部的竖线留出空白
    loc = matplotlib.dates.AutoDateLocator(maxticks=8)
    ax.xaxis.set_major_locator(loc)
    ax.xaxis.set_major_formatter(matplotlib.dates.ConciseDateFormatter(loc))
    ax.set_ylabel("BTC 收盘价（对数坐标）")
    ax.legend(loc="upper left")
    ax.set_title(f"相似日来自 {d.min().year}–{d.max().year}，有效季度≈{r.eff_periods:.0f}")


# =============================================================== B. 验证图（research note）

def cumulative_figure(cum: pd.Series, test_start, marks: dict, title: str):
    """B1 cum：逐题累加的 (base rate 扣分 − 相似法扣分) ÷ base rate 总扣分。
    最后一点正好等于整体技能分。marks：在这些点标出数值。"""
    fig, ax = plt.subplots(figsize=(10, 4.4))
    ax.axvspan(test_start, cum.index[-1], color=GRID, alpha=.6, lw=0)
    ax.text(test_start, 1, "  检验期", transform=ax.get_xaxis_transform(), va="top", color=MUTED)
    ax.axhline(0, color=MUTED, lw=1)
    ax.step(cum.index, cum.to_numpy(), where="post", color=INK, lw=2)
    for text, (d, dx, dy) in marks.items():      # marks：{说明: (日期, 文字横向偏移, 纵向偏移)}，单位是点
        v = cum.loc[d]
        ax.plot(d, v, "o", ms=6, color=INK, zorder=3)
        ax.annotate(f"{text} {v:+.1%}", (d, v), xytext=(dx, dy), textcoords="offset points",
                    ha="left" if dx >= 0 else "right", va="center", fontsize=10, color=INK,
                    bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=.9))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:+.0%}" if abs(v) > 1e-9 else "0"))
    ax.set_ylabel("到这一题为止累计的技能分")
    ax.set_title(title)
    return fig


def calibration_figure(cal: pd.DataFrame, overall: float, title: str):
    """B2 竖条：每组一根，条高 = 实际上先到比例（带 95% 区间），横短线 = 组内平均预测。
    cal 每行一组：pred、actual、lo、hi、k、n；overall：全部题的实际上先到比例。"""
    fig, ax = plt.subplots(figsize=(8, 4.8))
    x = np.arange(len(cal))
    ax.bar(x, cal["actual"], width=0.62, color=INK, alpha=.22, edgecolor="none")
    ax.errorbar(x, cal["actual"], yerr=[cal["actual"] - cal["lo"], cal["hi"] - cal["actual"]],
                fmt="none", ecolor=INK, elinewidth=1.6, capsize=4)
    ax.plot(x, cal["pred"], "_", ms=34, mew=3, color=UP, label="相似法的平均预测")
    ax.axhline(overall, color=BASE, lw=1.2, ls=DASH, label=f"全部题实际上先到 {overall:.0%}")
    for i, row in enumerate(cal.itertuples()):
        ax.text(i, 0.02, f"{int(row.k)}/{int(row.n)}\n实际 {row.actual:.0%}", ha="center", va="bottom",
                fontsize=9, color=INK)
    ax.set_xticks(x, [f"{name}\n预测 {p:.0%}" for name, p in zip(cal.index, cal["pred"])])
    ax.set_ylim(0, 1)
    ax.yaxis.set_major_formatter(PCT)
    ax.grid(axis="x", visible=False)
    ax.set_ylabel("实际上先到的比例（95% 区间）")
    ax.legend(loc="upper left", ncol=2)
    ax.set_title(title)
    return fig


def forest_figure(v: pd.DataFrame, null_band: tuple[float, float], title: str):
    """B3 v 每行一个变体：label、skill、lo、hi、main(bool)。null_band：无信号时技能分的期望范围。"""
    v = v.iloc[::-1]
    y = np.arange(len(v))
    fig, ax = plt.subplots(figsize=(8.2, 0.3 * len(v) + 1.6))
    ax.axvspan(*null_band, color=GRID, lw=0)
    ax.text(np.mean(null_band), len(v) - 0.2, "无信号时的期望", ha="center", va="bottom", fontsize=9, color=MUTED)
    ax.axvline(0, color=MUTED, lw=1)
    for i, (_, r) in enumerate(v.iterrows()):
        c = INK if r.main else (NEG if r.hi < 0 else MUTED)
        ax.plot([r.lo, r.hi], [i, i], color=c, lw=2.5, alpha=.45, solid_capstyle="round")
        ax.plot(r.skill, i, "o", ms=8 if r.main else 6, color=c)
    ax.set_yticks(y, v["label"], fontsize=9.5)
    for t, r in zip(ax.get_yticklabels(), v.itertuples()):
        if r.main:
            t.set_fontweight("bold")
    ax.set_ylim(-0.7, len(v) + 0.3)
    ax.grid(axis="y", visible=False)
    ax.xaxis.set_major_locator(MultipleLocator(0.05))
    ax.xaxis.set_major_formatter(PCT_SIGNED)
    ax.set_xlabel("方向技能分（点）与 95% 区间（线）；< 0 = 比 base rate 差，> 0 = 更好")
    ax.set_title(title)
    return fig


def simulation_figure(sims: dict[str, np.ndarray], observed: float, title: str, note: str):
    """B4 每种模拟世界一个小图，上下排列、共用横轴；蓝线 = 真实数据上的技能分。"""
    fig, axes = plt.subplots(len(sims), 1, figsize=(8.6, 2.3 * len(sims) + 1), sharex=True)
    allv = np.concatenate(list(sims.values()))
    bins = np.linspace(allv.min(), allv.max(), 32)
    for ax, (name, x) in zip(axes, sims.items()):
        ax.hist(x, bins=bins, color=BASE, alpha=.6, edgecolor="white", linewidth=1)
        ax.axvline(observed, color=UP, lw=2)
        ax.axvline(0, color=MUTED, lw=1, ls=":")
        ax.text(0.01, 0.92, name, transform=ax.transAxes, fontsize=10, color=INK, va="top")
        ax.set_ylabel("模拟次数")
        ax.grid(axis="x", visible=False)
    axes[0].annotate(f"真实数据 {observed:+.1%}", (observed, 1), xycoords=("data", "axes fraction"),
                     xytext=(5, -14), textcoords="offset points", color=UP, fontsize=10, fontweight="bold")
    axes[-1].xaxis.set_major_locator(MultipleLocator(0.02))
    axes[-1].xaxis.set_major_formatter(PCT_SIGNED)
    axes[-1].set_xlabel("方向技能分")
    axes[0].set_title(title)
    fig.text(0.1, -0.02, note, fontsize=9, color=MUTED)
    return fig
