"""Walk-forward 回放和打分：相似法 vs base rate。

  python validate.py --period dev                                              # 2013-2022
  python validate.py --period test --spec specs/spec_v1.json --confirm-locked  # 2023 起，规格已锁定
  python validate.py --period pooled                                           # 两段合并
"""
from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd

from engine import LABELS, Spec, analyze, load_data, outcomes

DEV_START = pd.Timestamp("2013-01-01")
TEST_START = pd.Timestamp("2023-01-01")
DEV_END = TEST_START - pd.Timedelta(days=1)


# ---------------------------------------------------------------- 回放

def replay(df: pd.DataFrame, dates, H: int, X: float, Y: float, spec: Spec = Spec()) -> pd.DataFrame:
    """对每个查询日记录相似法和 base rate 的四类概率，以及真实结局。
    df 只能包含本期允许读取的数据；结局未揭晓的查询日跳过。"""
    realized = outcomes(df, H, X, Y, spec)["label"]
    rows = []
    for t in dates:
        if pd.isna(realized.get(t)):
            continue
        try:
            r = analyze(df, t, H, X, Y, spec)
        except ValueError:
            continue
        row = {"date": t, "refused": not r.reliable, "n": len(r.analogues),
               "eff_periods": r.eff_periods,
               "extreme": any(f.startswith("EXTREME") for f in r.flags)}
        for lab in LABELS:
            row[f"m_{lab}"] = r.table.loc[lab, "prob"]
            row[f"b_{lab}"] = r.base_table.loc[lab, "prob"]
        row["realized"] = realized[t]          # 只在这里读，analyze 之后
        rows.append(row)
    return pd.DataFrame(rows).set_index("date")


# ---------------------------------------------------------------- 打分

def dir_q(p_up, p_dn):
    """分出胜负的条件下，上先到的概率。两者都为 0 时取 0.5。"""
    p_up, p_dn = np.asarray(p_up, float), np.asarray(p_dn, float)
    s = p_up + p_dn
    return np.where(s > 0, p_up / np.where(s > 0, s, 1), 0.5)


def per_query_scores(q: pd.DataFrame) -> pd.DataFrame:
    """每个查询一行：方向 Brier（只在分出胜负时有值）和四类 Brier，相似法 / base rate 各一份。"""
    out = pd.DataFrame(index=q.index)
    decided = q["realized"].isin(["up_first", "down_first"])
    y = (q["realized"] == "up_first").astype(float)
    out["q_m"] = dir_q(q["m_up_first"], q["m_down_first"])
    out["q_b"] = dir_q(q["b_up_first"], q["b_down_first"])
    out["dir_m"] = np.where(decided, (out["q_m"] - y) ** 2, np.nan)
    out["dir_b"] = np.where(decided, (out["q_b"] - y) ** 2, np.nan)
    four_m = sum((q[f"m_{lab}"] - (q["realized"] == lab)) ** 2 for lab in LABELS)
    four_b = sum((q[f"b_{lab}"] - (q["realized"] == lab)) ** 2 for lab in LABELS)
    out["four_m"], out["four_b"] = four_m, four_b
    out["up"] = np.where(decided, y, np.nan)
    out["refused"] = q["refused"]
    out["n"] = q["n"]
    return out


def skill(s: pd.DataFrame, kind: str = "dir") -> float:
    m, b = s[f"{kind}_m"].dropna(), s[f"{kind}_b"].dropna()
    return float(1 - m.sum() / b.sum()) if len(b) and b.sum() > 0 else np.nan


def block_bootstrap(s: pd.DataFrame, kind: str = "dir", n_boot: int = 2000, seed: int = 0):
    """按日历季度整块有放回抽样，返回技能分的 95% 区间。"""
    g = s[[f"{kind}_m", f"{kind}_b"]].dropna()
    if g.empty:
        return (np.nan, np.nan)
    per_q = g.groupby(g.index.to_period("Q")).sum().to_numpy()
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(per_q), size=(n_boot, len(per_q)))
    tot = per_q[idx].sum(axis=1)
    sk = 1 - tot[:, 0] / tot[:, 1]
    return tuple(np.percentile(sk, [2.5, 97.5]))


def calibration(s: pd.DataFrame) -> pd.DataFrame:
    d = s.dropna(subset=["up"])
    bins = pd.cut(d["q_m"], [-0.01, 0.45, 0.55, 1.01], labels=["偏空 <45%", "中性 45–55%", "偏多 >55%"])
    return d.groupby(bins, observed=False).agg(次数=("up", "size"), 平均预测=("q_m", "mean"),
                                                实际上先到=("up", "mean"))


def summarize(s: pd.DataFrame, n_boot: int, seed: int) -> dict:
    used = s[~s["refused"]]
    return {
        "查询次数": len(s),
        "拒报": int(s["refused"].sum()),
        "分出胜负(未拒报)": int(used["up"].notna().sum()),
        "方向Brier_相似法": used["dir_m"].mean(),
        "方向Brier_base": used["dir_b"].mean(),
        "方向技能分": skill(used, "dir"),
        "方向技能分_CI": block_bootstrap(used, "dir", n_boot, seed),
        "四类技能分": skill(used, "four"),
        "四类技能分_CI": block_bootstrap(used, "four", n_boot, seed),
    }


# ---------------------------------------------------------------- 报告

def fmt_pct(x):
    return "nan" if pd.isna(x) else f"{x:+.1%}"


def report(daily: pd.DataFrame, H: int, X: float, Y: float, spec: Spec, period: str,
           out: Path, n_boot: int = 2000, seed: int = 0, spec_sha: str | None = None) -> str:
    scores = per_query_scores(daily)
    main = scores.iloc[::H]                         # 起点偏移 0，每隔 H 天
    S = summarize(main, n_boot, seed)

    offsets = []
    for o in range(H):
        sub = scores.iloc[o::H]
        used = sub[~sub["refused"]]
        offsets.append({"offset": o, "方向技能分": skill(used, "dir"), "四类技能分": skill(used, "four"),
                        "查询": len(sub)})
    offsets = pd.DataFrame(offsets).set_index("offset")

    used_main = main[~main["refused"]]
    years = used_main.groupby(used_main.index.year).apply(
        lambda g: pd.Series({"查询": len(g), "分出胜负": int(g["up"].notna().sum()),
                             "方向技能分": skill(g, "dir"), "四类技能分": skill(g, "four")}))
    years = years.astype({"查询": int, "分出胜负": int})
    # 按 N 分组：包含拒报的查询，用来判断拒报门槛
    nb = pd.cut(main["n"], [-1, 14, 29, 49, 10_000], labels=["N<15", "15–29", "30–49", "≥50"])
    by_n = main.groupby(nb, observed=False).apply(
        lambda g: pd.Series({"查询": len(g), "方向技能分": skill(g, "dir")})).astype({"查询": int})

    cal = calibration(used_main)
    L = [f"# 验证报告 · {period}",
         "",
         f"- 区间：{main.index[0].date()} ~ {main.index[-1].date()}（查询日），H={H}，X={X:.1%}，Y={Y:.1%}",
         f"- 规格：{json.dumps(asdict(spec), ensure_ascii=False)}" + (f"，sha256={spec_sha}" if spec_sha else ""),
         f"- 主结果：起点偏移 0、每隔 {H} 天一个查询；bootstrap 按季度分块，{n_boot} 次，seed={seed}",
         "",
         "## 主结果",
         "",
         "| 指标 | 值 |",
         "|---|---|",
         f"| 查询次数 | {S['查询次数']} |",
         f"| 拒报 | {S['拒报']} ({S['拒报'] / max(S['查询次数'], 1):.0%}) |",
         f"| 分出胜负的查询（未拒报） | {S['分出胜负(未拒报)']} |",
         f"| 方向 Brier：相似法 / base rate | {S['方向Brier_相似法']:.4f} / {S['方向Brier_base']:.4f} |",
         f"| **方向技能分** [95% 区间] | **{fmt_pct(S['方向技能分'])}** "
         f"[{fmt_pct(S['方向技能分_CI'][0])}, {fmt_pct(S['方向技能分_CI'][1])}] |",
         f"| 四类技能分（辅助） [95% 区间] | {fmt_pct(S['四类技能分'])} "
         f"[{fmt_pct(S['四类技能分_CI'][0])}, {fmt_pct(S['四类技能分_CI'][1])}] |",
         "",
         "## 起点偏移检查（每种偏移各自每隔 H 天）",
         "",
         f"- 方向技能分：最小 {fmt_pct(offsets['方向技能分'].min())}，中位 {fmt_pct(offsets['方向技能分'].median())}，"
         f"最大 {fmt_pct(offsets['方向技能分'].max())}；为正的偏移 {int((offsets['方向技能分'] > 0).sum())}/{H}",
         f"- 四类技能分：最小 {fmt_pct(offsets['四类技能分'].min())}，中位 {fmt_pct(offsets['四类技能分'].median())}，"
         f"最大 {fmt_pct(offsets['四类技能分'].max())}",
         "",
         "## 校准表（未拒报、分出胜负）",
         "",
         cal.to_markdown(floatfmt=("", ".0f", ".2f", ".2f")),
         "",
         "## 逐年（主结果的查询）",
         "",
         years.to_markdown(floatfmt=("", ".0f", ".0f", "+.2f", "+.2f")),
         "",
         "## 按相似日个数 N 分组（含拒报的查询，用来判断拒报门槛）",
         "",
         by_n.to_markdown(floatfmt=("", ".0f", "+.2f")),
         ""]
    text = "\n".join(L)
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.md").write_text(text)
    daily.to_csv(out / "queries_daily.csv")
    offsets.to_csv(out / "offsets.csv")
    return text


def pooled(out: Path, H: int) -> None:
    """开发期和检验期用同一套规格，每题只用当天以前的数据，所以可以合起来算一个总成绩。"""
    s = pd.concat([per_query_scores(pd.read_csv(out / p / "queries_daily.csv", index_col=0,
                                                parse_dates=True)).iloc[::H] for p in ("dev", "test")])
    r = summarize(s, n_boot=2000, seed=0)
    lo, hi = r["方向技能分_CI"]
    text = (f"# 合并成绩 · dev + test\n\n题数 {r['查询次数']}，拒报 {r['拒报']}，分出方向 {r['分出胜负(未拒报)']}\n\n"
            f"方向技能分 {r['方向技能分']:+.1%}  95% 区间 [{lo:+.1%}, {hi:+.1%}]\n")
    (out / "pooled.md").write_text(text)
    print(text)


# ---------------------------------------------------------------- 入口

def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--period", choices=["dev", "test", "pooled"], required=True)
    ap.add_argument("--data", default="data/btcusd_daily.csv")
    ap.add_argument("--spec", help="检验期必须提供锁定的规格文件")
    ap.add_argument("--confirm-locked", action="store_true")
    ap.add_argument("--out", default="out")
    a = ap.parse_args(argv)

    if a.period == "pooled":
        return pooled(Path(a.out), H=20)
    df = load_data(a.data)
    if a.period == "dev":
        H, X, Y, spec, sha = 20, 0.05, 0.05, Spec(), None
        df = df.loc[:DEV_END]                       # 物理截断：检验期的价格一行都不读
        dates = df.loc[DEV_START:].index
    else:
        if not (a.spec and a.confirm_locked):
            raise SystemExit("检验期需要锁定的规格文件：--spec specs/spec_v1.json --confirm-locked")
        raw = Path(a.spec).read_bytes()
        sha = hashlib.sha256(raw).hexdigest()
        cfg = json.loads(raw)
        if not cfg["status"].startswith("LOCKED"):
            raise SystemExit("规格文件还是草稿：把 status 改成 LOCKED 再跑")
        H, X, Y = cfg["H"], cfg["X"], cfg["Y"]
        spec = Spec(**cfg["spec"])
        dates = df.loc[TEST_START:].index

    daily = replay(df, dates, H, X, Y, spec)
    text = report(daily, H, X, Y, spec, a.period, Path(a.out) / a.period, spec_sha=sha)
    print(text)


if __name__ == "__main__":
    main()
