"""敏感性分析：23 种相似定义，每种只改主规格一处。清单事先锁定在 specs/spec_sensitivity.json。
→ out/sensitivity/"""
from __future__ import annotations

import hashlib
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from engine import Spec, load_data
from validate import TEST_START, per_query_scores, replay, skill, block_bootstrap

SPEC_FILE = Path("specs/spec_sensitivity.json")
OUT = Path("out/sensitivity")
FIRST_QUERY = pd.Timestamp("2014-01-01")
MAIN = dict(H=20, X=0.05, Y=0.05, spec=Spec())

# 清单里每个 id 对应的改动（文字说明见 spec_sensitivity.json）
VARIANTS = {
    "主规格": {},
    "A1": dict(spec=replace(Spec(), top_frac=0.05)),
    "A2": dict(spec=replace(Spec(), top_frac=0.20)),
    "A3": dict(spec=replace(Spec(), top_k=50)),
    "B1": dict(spec=replace(Spec(), features=("drawdown", "vol"))),
    "B2": dict(spec=replace(Spec(), features=("trend", "vol"))),
    "B3": dict(spec=replace(Spec(), features=("trend", "drawdown"))),
    "C1": dict(spec=replace(Spec(), trend_win=30)),
    "C2": dict(spec=replace(Spec(), trend_win=120)),
    "C3": dict(spec=replace(Spec(), dd_win=60)),
    "C4": dict(spec=replace(Spec(), vol_win=60)),
    "D1": dict(spec=replace(Spec(), features=("trend", "drawdown", "vol", "trend365"))),
    "D2": dict(spec=replace(Spec(), features=("trend", "drawdown", "vol", "volume_ratio"))),
    "E1": dict(spec=replace(Spec(), distance="rank")),
    "E2": dict(spec=replace(Spec(), distance="mahal")),
    "F1": dict(spec=replace(Spec(), regime="trend_sign")),
    "F2": dict(spec=replace(Spec(), regime="vol_tercile")),
    "G1": dict(X=0.03, Y=0.03),
    "G2": dict(X=0.10, Y=0.10),
    "G3": dict(X=1.0, Y=1.0, spec=replace(Spec(), barrier="vol")),
    "H1": dict(H=10),
    "H2": dict(H=40),
    "I1": dict(spec=replace(Spec(), pool_start="2013-01-01")),
    "I2": dict(spec=replace(Spec(), min_n=25)),
}

# R2 要去掉的极端行情（运行前写定）
EXTREME_SPELLS = [("2017-11-01", "2018-02-28"), ("2020-03-01", "2020-03-31")]


def query_dates(df: pd.DataFrame, H: int) -> pd.DatetimeIndex:
    """和合并成绩同一套网格：开发期从 2013-01-01、检验期从 2023-01-01 起每隔 H 天，只留 2014 年以后。"""
    dev = pd.date_range("2013-01-01", TEST_START - pd.Timedelta(days=1), freq=f"{H}D")
    test = pd.date_range(TEST_START, df.index[-1], freq=f"{H}D")
    d = dev.append(test)
    return d[d >= FIRST_QUERY]


def score(s: pd.DataFrame) -> dict:
    used = s[~s["refused"]]
    lo, hi = block_bootstrap(used, "dir", 2000, 0)
    dev, test = used[used.index < TEST_START], used[used.index >= TEST_START]
    return {"题数": len(s), "拒报": int(s["refused"].sum()), "分出方向": int(used["up"].notna().sum()),
            "技能分": skill(used, "dir"), "区间低": lo, "区间高": hi,
            "开发期": skill(dev, "dir"), "检验期": skill(test, "dir")}


def main():
    raw = SPEC_FILE.read_bytes()
    if not json.loads(raw)["status"].startswith("LOCKED"):
        raise SystemExit("spec_sensitivity.json 还没锁定")
    sha = hashlib.sha256(raw).hexdigest()
    OUT.mkdir(parents=True, exist_ok=True)
    df = load_data("data/btcusd_daily.csv")

    scores, rows = {}, []
    for vid, change in VARIANTS.items():
        cfg = {**MAIN, **change}
        q = replay(df, query_dates(df, cfg["H"]), cfg["H"], cfg["X"], cfg["Y"], cfg["spec"])
        q.to_csv(OUT / f"queries_{vid}.csv")
        s = per_query_scores(q)
        scores[vid] = s
        rows.append({"id": vid, **score(s)})
        print(f"{vid:5s} 技能分 {rows[-1]['技能分']:+.1%}  [{rows[-1]['区间低']:+.1%}, {rows[-1]['区间高']:+.1%}]", flush=True)

    table = pd.DataFrame(rows).set_index("id")

    # 辅助：只用主规格也回答了的共同题（H 相同的变体才有意义）
    main_ok = scores["主规格"].index[~scores["主规格"]["refused"]]
    common = {}
    for vid, s in scores.items():
        if VARIANTS[vid].get("H", 20) != 20:
            continue
        sub = s.loc[s.index.intersection(main_ok)]
        common[vid] = skill(sub[~sub["refused"]], "dir")
    table["共同题技能分"] = pd.Series(common)
    table.to_csv(OUT / "variants.csv")

    # 稳健性 R1：逐年去掉一年；R2：去掉极端行情
    s = scores["主规格"]
    used = s[~s["refused"]]
    r1 = {y: skill(used[used.index.year != y], "dir") for y in sorted(set(used.index.year))}
    mask = np.zeros(len(used), bool)
    for a, b in EXTREME_SPELLS:
        mask |= (used.index >= a) & (used.index <= b)
    r2 = {"去掉的题": int(mask.sum()), "技能分": skill(used[~mask], "dir"),
          "区间": block_bootstrap(used[~mask], "dir", 2000, 0)}
    pd.Series(r1, name="去掉该年后的技能分").to_csv(OUT / "leave_one_year_out.csv")

    # 事先写好的读法
    v = table.drop(index="主规格")
    med = v["技能分"].median()
    n_pos = int((v["区间低"] > 0).sum())
    verdict = ("结论稳定" if abs(med) <= 0.05 and n_pos <= 2 else "依赖定义")

    fmt = lambda x: "—" if pd.isna(x) else f"{x:+.1%}"
    L = ["# 敏感性分析结果（探索性）", "",
         f"- 清单：spec_sensitivity.json，sha256={sha}",
         f"- 查询：{FIRST_QUERY.date()} 起，开发期 / 检验期两套网格各自每隔 H 天，起点偏移 0",
         "- 主成绩：方向 Brier 技能分；区间为季度 block bootstrap 95%（2000 次，seed=0）",
         "- 比合并成绩多 1 题（2022-12-20）：开发期运行时数据截断在 2022-12-31，它的结局当时还没揭晓", "",
         "| id | 题数 | 拒报 | 分出方向 | 技能分 | 95% 区间 | 开发期 | 检验期 | 共同题 |",
         "|---|---|---|---|---|---|---|---|---|"]
    for vid, r in table.iterrows():
        L.append(f"| {vid} | {int(r['题数'])} | {int(r['拒报'])} | {int(r['分出方向'])} | {fmt(r['技能分'])} | "
                 f"[{fmt(r['区间低'])}, {fmt(r['区间高'])}] | {fmt(r['开发期'])} | {fmt(r['检验期'])} | "
                 f"{fmt(r['共同题技能分'])} |")
    L += ["", "## 按事先写好的读法",
          f"- 23 个变体技能分中位数 {fmt(med)}；区间下限 > 0 的变体 {n_pos} 个",
          f"- 判定：**{verdict}**", "",
          "## 稳健性（主规格）",
          "R1 逐年去掉一年后的技能分：" + "，".join(f"{y} {fmt(x)}" for y, x in r1.items()),
          f"R2 去掉极端行情 {EXTREME_SPELLS}：去掉 {r2['去掉的题']} 题，技能分 {fmt(r2['技能分'])} "
          f"[{fmt(r2['区间'][0])}, {fmt(r2['区间'][1])}]"]
    text = "\n".join(L)
    (OUT / "report.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
