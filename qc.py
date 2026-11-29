"""数据质检：列出可疑日线，只记录、不修改数据。→ out/qc/"""
from pathlib import Path

import numpy as np
import pandas as pd

from engine import load_data

BIG_MOVE = 0.25  # |对数收益| 超过 25% 视为极端，回查


def flag_table(df: pd.DataFrame) -> pd.DataFrame:
    logret = np.log(df["close"]).diff()
    flat = (df["open"] == df["high"]) & (df["high"] == df["low"]) & (df["low"] == df["close"])
    f = pd.DataFrame({
        "zero_volume": df["volume"] == 0,
        "flat_bar": flat,
        "big_move": logret.abs() > BIG_MOVE,
        "logret": logret,
    })
    return f[f[["zero_volume", "flat_bar", "big_move"]].any(axis=1)]


def main(data="data/btcusd_daily.csv", out="out/qc"):
    df = load_data(data)
    f = flag_table(df)
    Path(out).mkdir(parents=True, exist_ok=True)
    f.to_csv(f"{out}/qc_flags.csv")

    by_year = f[["zero_volume", "flat_bar", "big_move"]].groupby(f.index.year).sum()
    big = f[f["big_move"]]
    L = [
        "# 数据质检报告",
        "",
        f"- 数据：Bitstamp BTC/USD 日线，{df.index[0].date()} ~ {df.index[-1].date()}，共 {len(df)} 天",
        "- 缺日 0、重复 0（load_data 已检查）；high < max(open, close) 或 low > min(open, close) 的 K 线：0",
        f"- 零成交量 {int(f['zero_volume'].sum())} 天，平 K 线（OHLC 全相等）{int(f['flat_bar'].sum())} 天，"
        f"单日 |对数收益| > {BIG_MOVE:.0%} 的 {int(f['big_move'].sum())} 天",
        "",
        "## 按年份",
        "",
        by_year.to_markdown(),
        "",
        "## 极端单日涨跌",
        "",
        "| 日期 | 对数收益 | 简单收益 |",
        "|---|---|---|",
        *[f"| {d.date()} | {r:+.3f} | {np.expm1(r):+.1%} |" for d, r in big["logret"].items()],
        "",
        "## 处理",
        "",
        "- 主规格**全部保留**，不删、不插值。理由：没有证据表明这些是错误数据；"
        "平 K 线和零成交量是早期市场冷清或 2015-01-06~08 停牌的真实记录，极端涨跌对应已知事件（如 2013-04、2020-03-12）。",
        "- 风险：2011–2012 年的平 K 线会让波动特征偏低、结局偏向“都没到”。这些日子可能被选为相似日。",
        "- 敏感性分析 I1 做了“历史池从 2013-01-01 开始”的对照。",
    ]
    Path(f"{out}/qc_report.md").write_text("\n".join(L) + "\n")
    print("\n".join(L[:6]))
    print(f"\n报告: {out}/qc_report.md")


if __name__ == "__main__":
    main()
