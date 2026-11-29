"""检查 95% 区间准不准：把真实日线切段打乱重拼成假历史，按主流程跑一遍，
看区间盖住真实值（全部模拟的平均技能分）的比例。→ out/ci_check/

  python ci_check.py --sims 300
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from engine import Spec, load_data
from sensitivity import query_dates
from validate import block_bootstrap, per_query_scores, replay, skill

OUT = Path("out/ci_check")
DATA = "data/btcusd_daily.csv"


def synthetic(df: pd.DataFrame, block: int, seed: int) -> pd.DataFrame:
    """按块重抽日线：每天用"相对前一天收盘"的比例表示，拼好后再连乘回价格。"""
    prev = df["close"].shift(1)
    rel = pd.DataFrame({k: df[k] / prev for k in ["open", "high", "low", "close"]}).iloc[1:]
    rel["volume"] = df["volume"].iloc[1:]
    rng = np.random.default_rng(seed)
    n = len(rel)
    starts = rng.integers(0, n - block, size=n // block + 1)
    pick = np.concatenate([np.arange(s, s + block) for s in starts])[:n]
    r = rel.iloc[pick].to_numpy()
    close = 100 * np.cumprod(r[:, 3])
    prev_c = np.concatenate([[100], close[:-1]])
    out = pd.DataFrame({"open": prev_c * r[:, 0], "high": prev_c * r[:, 1], "low": prev_c * r[:, 2],
                        "close": close, "volume": r[:, 4]}, index=df.index[1:])
    return out


def one(args):
    block, seed = args
    df = synthetic(load_data(DATA), block, seed)
    q = replay(df, query_dates(df, 20), 20, 0.05, 0.05, Spec())
    s = per_query_scores(q)
    used = s[~s["refused"]]
    lo, hi = block_bootstrap(used, "dir", 2000, 0)
    return {"block": block, "seed": seed, "skill": skill(used, "dir"), "lo": lo, "hi": hi,
            "decided": int(used["up"].notna().sum())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sims", type=int, default=300)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    jobs = [(b, s) for b in (20, 120) for s in range(a.sims)]
    with ProcessPoolExecutor() as ex:
        res = pd.DataFrame(list(ex.map(one, jobs)))
    res.to_csv(OUT / "sims.csv", index=False)

    L = ["# 95% 区间准不准：模拟检查", "",
         f"每种块长各 {a.sims} 条模拟历史；流程和主结果完全一样（2014 起每隔 20 天、季度 block bootstrap 2000 次）。", "",
         "| 块长 | 真实技能分（模拟平均） | 模拟技能分实际标准差 | 区间暗示的标准差（平均宽度÷3.92） | 区间盖住真实值 | 区间盖住 0 |",
         "|---|---|---|---|---|---|"]
    for b, g in res.groupby("block"):
        truth = g["skill"].mean()
        cover = ((g["lo"] <= truth) & (truth <= g["hi"])).mean()
        cover0 = ((g["lo"] <= 0) & (0 <= g["hi"])).mean()
        L.append(f"| {b} 天 | {truth:+.1%} | {g['skill'].std():.1%} | {((g['hi'] - g['lo']) / 3.92).mean():.1%} | "
                 f"{cover:.0%} | {cover0:.0%} |")
    text = "\n".join(L)
    (OUT / "report.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
