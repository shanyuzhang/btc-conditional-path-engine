"""Bitstamp vs Coinbase 交叉核对：逐日对比价格和标签，再用同一规格在两边重跑打分。
→ out/crosscheck/"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from engine import Spec, compute_features, compute_outcomes, load_data
from sensitivity import query_dates, score
from validate import per_query_scores, replay

OUT = Path("out/crosscheck")
FIRST_QUERY = pd.Timestamp("2016-01-01")   # Coinbase 历史从 2015-07-20 开始，留半年给特征和历史池


def qc(df: pd.DataFrame) -> dict:
    full = pd.date_range(df.index[0], df.index[-1], freq="D")
    return {"天数": len(df), "缺日": len(full.difference(df.index)),
            "OHLC矛盾": int(((df.high < df[["open", "close"]].max(axis=1)) |
                           (df.low > df[["open", "close"]].min(axis=1))).sum()),
            "零成交量": int((df.volume == 0).sum()),
            "平K线": int((df[["open", "high", "low"]].eq(df.close, axis=0).all(axis=1)).sum())}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    bs = load_data("data/btcusd_daily.csv")
    cb = load_data("data/coinbase_btcusd_daily.csv")        # load_data 本身会拒绝缺日
    start, end = cb.index[0], min(bs.index[-1], cb.index[-1])
    bs_short = bs.loc[start:]

    # ---- 1/2 逐日对比（共同日期）
    b, c = bs.loc[start:end], cb.loc[start:end]
    gap = (c.close / b.close - 1)
    ret_corr = np.log(b.close).diff().corr(np.log(c.close).diff())
    fb, fc = compute_features(b), compute_features(c)
    feat_corr = {f: fb[f].corr(fc[f]) for f in ["trend", "drawdown", "vol"]}
    lb = compute_outcomes(b, 20, 0.05, 0.05)["label"]
    lc = compute_outcomes(c, 20, 0.05, 0.05)["label"]
    both = lb.notna() & lc.notna()
    agree = (lb[both] == lc[both]).mean()
    flip = ((lb[both] == "up_first") & (lc[both] == "down_first") |
            (lb[both] == "down_first") & (lc[both] == "up_first")).mean()
    by_year = gap.abs().groupby(gap.index.year).agg(["median", "max", lambda x: int((x > 0.01).sum())])
    by_year.columns = ["median", "max", "n_big"]
    big = gap[gap.abs() > 0.01]
    pd.DataFrame({"bitstamp": b.close, "coinbase": c.close, "gap": gap}).to_csv(OUT / "daily_gap.csv")

    # ---- 3 同一主规格三种数据重跑
    runs = {}
    for name, df in [("Bitstamp 全部历史", bs), ("Bitstamp 2015-07-20 起", bs_short), ("Coinbase", cb)]:
        d = query_dates(df, 20)
        d = d[(d >= FIRST_QUERY) & (d <= end)]
        q = replay(df, d, 20, 0.05, 0.05, Spec())
        q.to_csv(OUT / f"queries_{name.split()[0]}_{len(df)}.csv")
        runs[name] = score(per_query_scores(q))
    res = pd.DataFrame(runs).T

    # 同一题两边给的方向概率有多像
    qa = pd.read_csv(OUT / f"queries_Bitstamp_{len(bs_short)}.csv", index_col=0, parse_dates=True)
    qb = pd.read_csv(OUT / f"queries_Coinbase_{len(cb)}.csv", index_col=0, parse_dates=True)
    ok = qa.index.intersection(qb.index)
    ok = ok[~qa.loc[ok, "refused"] & ~qb.loc[ok, "refused"]]
    pa = qa.loc[ok, "m_up_first"] / (qa.loc[ok, "m_up_first"] + qa.loc[ok, "m_down_first"])
    pb = qb.loc[ok, "m_up_first"] / (qb.loc[ok, "m_up_first"] + qb.loc[ok, "m_down_first"])

    fmt = lambda x: "—" if pd.isna(x) else f"{x:+.1%}"
    L = ["# R3 Bitstamp vs Coinbase 交叉核对", "",
         f"共同区间 {start.date()} ~ {end.date()}（{len(b)} 天）", "",
         "## 1. 质检", "", "| | 天数 | 缺日 | OHLC 矛盾 | 零成交量 | 平 K 线 |", "|---|---|---|---|---|---|"]
    for name, df in [("Bitstamp（共同区间）", b), ("Coinbase", c)]:
        r = qc(df)
        L.append(f"| {name} | {r['天数']} | {r['缺日']} | {r['OHLC矛盾']} | {r['零成交量']} | {r['平K线']} |")
    L += ["", "## 2. 逐日对比", "",
          f"- 收盘价差（Coinbase / Bitstamp − 1）：中位数 {gap.median():+.3%}，|差| 中位数 {gap.abs().median():.3%}，"
          f"|差| > 1% 的有 {len(big)} 天",
          f"- 日对数收益相关 {ret_corr:.4f}",
          "- 特征相关：" + "，".join(f"{k} {v:.4f}" for k, v in feat_corr.items()),
          f"- 结局标签（H=20, ±5%）逐日一致率 {agree:.1%}；一边上先到、另一边下先到的 {flip:.2%}", "",
          "| 年份 | \\|差\\| 中位数 | \\|差\\| 最大 | \\|差\\| > 1% 天数 |", "|---|---|---|---|"]
    L += [f"| {y} | {r['median']:.3%} | {r['max']:.2%} | {int(r['n_big'])} |" for y, r in by_year.iterrows()]
    L += ["", "逐日价差见 out/crosscheck/daily_gap.csv"]
    L += ["", f"## 3. 同一主规格重跑（{FIRST_QUERY.date()} 起，每隔 20 天）", "",
          "| 数据 | 题数 | 拒报 | 分出方向 | 技能分 | 95% 区间 |", "|---|---|---|---|---|---|"]
    for name, r in res.iterrows():
        L.append(f"| {name} | {int(r['题数'])} | {int(r['拒报'])} | {int(r['分出方向'])} | {fmt(r['技能分'])} | "
                 f"[{fmt(r['区间低'])}, {fmt(r['区间高'])}] |")
    L += ["", f"同一题两边都没拒报的 {len(ok)} 题：相似法给的方向概率 q 相关 {pa.corr(pb):.3f}，"
              f"|差| 中位数 {(pa - pb).abs().median():.1%}"]
    text = "\n".join(L)
    (OUT / "report.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
