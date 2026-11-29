"""读已有结果，生成 research note 用的图。→ out/figures/"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

import plots
from engine import analyze, load_data, wilson
from validate import TEST_START, per_query_scores

OUT = Path("out/figures")
SHORT = {  # 森林图上的简称，完整说明见 specs/spec_sensitivity.json
    "A1": "最近 5%", "A2": "最近 20%", "A3": "固定最近 50 天", "B1": "去掉趋势", "B2": "去掉回撤",
    "B3": "去掉波动", "C1": "趋势 30 天", "C2": "趋势 120 天", "C3": "回撤看 60 天", "C4": "波动 60 天",
    "D1": "加一年期趋势", "D2": "加成交量变化", "E1": "分位数距离", "E2": "Mahalanobis 距离",
    "F1": "只找同向趋势", "F2": "只找同档波动", "G1": "目标 ±3%", "G2": "目标 ±10%",
    "G3": "目标按波动定", "H1": "H = 10 天", "H2": "H = 40 天", "I1": "历史池从 2013 起", "I2": "拒报门槛 N≥25"}


def main_scores() -> pd.DataFrame:
    q = pd.read_csv("out/sensitivity/queries_主规格.csv", index_col=0, parse_dates=True)
    s = per_query_scores(q)
    return s[~s["refused"]].dropna(subset=["up"])          # 没拒报、且分出方向的题


def b1(s: pd.DataFrame):
    cum = (s["dir_b"] - s["dir_m"]).cumsum() / s["dir_b"].sum()   # 最后一点 = 整体技能分
    marks = {"最高": (cum.idxmax(), 10, 0), "开发期结束": (cum.loc[:TEST_START].index[-1], -10, -12),
             "最后": (cum.index[-1], -10, 14)}
    title = f"相似法的领先全部来自 2015–2017 年，之后一路吐回，最后累计 {cum.iloc[-1]:+.1%}"
    return plots.cumulative_figure(cum, TEST_START, marks, title)


def b2(s: pd.DataFrame):
    bins = pd.qcut(s["q_m"], 5, labels=["最偏空", "第 2 组", "第 3 组", "第 4 组", "最偏多"])  # 按预测分五等份
    rows = {}
    for name, g in s.groupby(bins, observed=True):
        k, n = int(g["up"].sum()), len(g)
        lo, hi = wilson(k, n)
        rows[name] = {"pred": g["q_m"].mean(), "actual": k / n, "lo": lo, "hi": hi, "k": k, "n": n}
    cal = pd.DataFrame(rows).T.astype(float)
    lo_g, hi_g = cal["actual"].iloc[0], cal["actual"].iloc[-1]
    title = f"预测最偏多的一组实际 {hi_g:.0%} 先涨，最偏空的一组 {lo_g:.0%}；五组区间大面积重叠"
    return plots.calibration_figure(cal, s["up"].mean(), title)


def null_band() -> tuple[float, float]:
    sims = pd.read_csv("out/ci_check/sims.csv")
    m = sims.groupby("block")["skill"].mean()
    return float(m.min()), float(m.max())


def b3():
    v = pd.read_csv("out/sensitivity/variants.csv", index_col=0)
    df = pd.DataFrame({
        "label": [("主规格" if i == "主规格" else f"{i}  {SHORT[i]}") for i in v.index],
        "skill": v["技能分"], "lo": v["区间低"], "hi": v["区间高"], "main": v.index == "主规格"})
    return plots.forest_figure(df, null_band(), "换 23 种相似定义，没有一种稳定地比 base rate 好")


def b4(observed: float):
    sims = pd.read_csv("out/ci_check/sims.csv")
    lab = {20: "无信号世界（块长 20 天）", 120: "无信号世界（块长 120 天）"}
    d = {lab[b]: g["skill"].to_numpy() for b, g in sims.groupby("block")}
    cover = {b: ((g["lo"] <= g["skill"].mean()) & (g["skill"].mean() <= g["hi"])).mean()
             for b, g in sims.groupby("block")}
    share = (sims["skill"] >= observed).mean()
    note = (f"各 {len(sims) // 2} 次模拟。95% 区间盖住真实值的比例：块长 20 天 {cover[20]:.0%}，120 天 {cover[120]:.0%}。"
            f"模拟中 {share:.0%} 的技能分 ≥ {observed:+.1%}。")
    return plots.simulation_figure(d, observed, f"真实数据的 {observed:+.1%} 在完全没有信号的世界里很常见", note)


def main():
    s = main_scores()
    observed = 1 - s["dir_m"].sum() / s["dir_b"].sum()
    for name, fig in [("B1_cumulative", b1(s)), ("B2_calibration", b2(s)),
                      ("B3_sensitivity", b3()), ("B4_ci_check", b4(observed))]:
        plots.save(fig, OUT / f"{name}.png", svg=True)
    df = load_data("data/btcusd_daily.csv")
    for date in ["2020-06-30", "2026-09-17"]:
        plots.save(plots.query_figure(analyze(df, date)), OUT / f"A_query_{date}.png", svg=True)
    print(f"图已写到 {OUT}/")


if __name__ == "__main__":
    main()
