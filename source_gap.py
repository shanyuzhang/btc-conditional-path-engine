"""两家技能分的差别从哪来：一次只把一样东西从 Bitstamp 换成 Coinbase。
→ out/crosscheck/source_gap.md"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

import engine
from engine import Spec, compute_outcomes, load_data
from sensitivity import query_dates
from validate import per_query_scores, replay, skill

OUT = Path("out/crosscheck")


def run(feat_src: pd.DataFrame, label_src: pd.DataFrame, dates) -> pd.DataFrame:
    """用 feat_src 的价格算特征、挑相似日，用 label_src 的价格给历史打结局标签。
    截断仍由 analyze 完成：label_src 也只取到查询日为止。"""
    original = engine.outcomes
    engine.outcomes = lambda df, H, X, Y, spec=Spec(): compute_outcomes(label_src.loc[:df.index[-1]], H, X, Y)
    try:
        return replay(feat_src, dates, 20, 0.05, 0.05, Spec())
    finally:
        engine.outcomes = original


def scored(q: pd.DataFrame, realized: pd.Series, refused: pd.Series | None = None) -> float:
    q = q.assign(realized=realized.reindex(q.index))
    if refused is not None:
        q = q.assign(refused=refused.reindex(q.index))
    s = per_query_scores(q)
    return skill(s[~s["refused"]], "dir")


def main():
    cb = load_data("data/coinbase_btcusd_daily.csv")
    bs = load_data("data/btcusd_daily.csv").loc[cb.index[0]:]
    end = min(bs.index[-1], cb.index[-1])
    d = query_dates(bs, 20)
    d = d[(d >= "2016-01-01") & (d <= end)]

    real_b = compute_outcomes(bs, 20, 0.05, 0.05)["label"]
    real_c = compute_outcomes(cb, 20, 0.05, 0.05)["label"]
    q_bb, q_cc = run(bs, bs, d), run(cb, cb, d)          # 特征来源 + 历史标签来源
    q_cb, q_bc = run(cb, bs, d), run(bs, cb, d)
    ref = q_bb["refused"] | q_cc["refused"]               # 统一拒报：两边任一拒报就不算

    steps = [
        ("全部用 Bitstamp", scored(q_bb, real_b, q_bb["refused"])),
        ("④ 拒报统一成两边都答的题", scored(q_bb, real_b, ref)),
        ("① 历史结局换成 Coinbase", scored(q_bc, real_b, ref)),
        ("② 相似日挑选也换成 Coinbase", scored(q_cc, real_b, ref)),
        ("③ 被打分的真实结局也换成 Coinbase", scored(q_cc, real_c, ref)),
        ("全部用 Coinbase（各自拒报）", scored(q_cc, real_c, q_cc["refused"])),
    ]
    # 反过来的顺序：先换挑选、再换历史结局，检查拆分是否依赖顺序
    alt = [("① ′ 只换相似日挑选", scored(q_cb, real_b, ref)),
           ("② ′ 再换历史结局", scored(q_cc, real_b, ref))]

    # 历史结局在两家之间有多少不同（按年份）
    ok = real_b.notna() & real_c.notna()
    agree = (real_b[ok] == real_c[ok]).groupby(real_b[ok].index.year).mean()

    L = ["# Bitstamp vs Coinbase：技能分差别从哪来", "",
         f"同一批 {len(d)} 个查询日（2016 起每隔 20 天，结局已揭晓的 199 个），两边都用 2015-07-20 起的历史。每一步只多换一样东西。", "",
         "| 步骤 | 技能分 | 和上一步比 |", "|---|---|---|"]
    prev = None
    for name, v in steps:
        L.append(f"| {name} | {v:+.1%} | {'' if prev is None else f'{v - prev:+.1%}'} |")
        prev = v
    L += ["", "换个顺序（从第 ④ 步之后开始）：" + "，".join(f"{n} {v:+.1%}" for n, v in alt), "",
          "历史结局标签（H=20, ±5%）两家一致的比例：" +
          "，".join(f"{y} {a:.1%}" for y, a in agree.items())]
    text = "\n".join(L)
    (OUT / "source_gap.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
