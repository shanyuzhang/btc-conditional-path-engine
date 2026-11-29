"""Engine：给定日期 t、观察天数 H、上涨幅度 X、下跌幅度 Y，找历史上状态相似的日子，
统计它们之后 H 天先碰 +X% 还是先碰 -Y%，并和 base rate 对照。只用 t 及以前的数据。

  python engine.py --date 2026-09-17 --horizon 20 --up 0.05 --down 0.05 --plot out/q.png
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

LABELS = ["up_first", "down_first", "neither", "same_day_both"]
LABEL_ZH = {"up_first": "上先到", "down_first": "下先到",
            "neither": "都没到", "same_day_both": "同日双触"}
FEATURES = ["trend", "drawdown", "vol"]                 # 主规格的三个特征
EXTRA_FEATURES = ["trend365", "volume_ratio"]          # 只在敏感性分析里用


@dataclass(frozen=True)
class Spec:
    """主规格。所有可调参数都在这里，代码里没有散落的魔法数字。"""
    trend_win: int = 60      # 趋势：ln(C_t / C_{t-60})
    dd_win: int = 20         # 回撤：C_t / 近 20 日最高价 - 1（含当日）
    vol_win: int = 20        # 波动：近 20 个日对数收益率的标准差
    top_frac: float = 0.10   # 取距离最近的前 10% 作为候选
    min_n: int = 15          # 少于这个数 → 不给概率
    min_eff_periods: float = 6.0  # 有效季度数低于这个 → 不给概率
    # ---- 以下只在敏感性分析里改，默认值 = 主规格
    features: tuple = ("trend", "drawdown", "vol")
    distance: str = "iqr"         # iqr: IQR 缩放欧氏 | rank: 分位数欧氏 | mahal: Mahalanobis
    top_k: int | None = None      # 给定时取最近 K 天，代替 top_frac
    regime: str | None = None     # None | "trend_sign" | "vol_tercile"
    pool_start: str | None = None # 历史池起点，None = 数据起点
    barrier: str = "fixed"        # fixed: X/Y 是固定百分比 | vol: X/Y 是 vol20×√H 的倍数


# ---------------------------------------------------------------- 数据

def load_data(path: str | Path) -> pd.DataFrame:
    df = pd.read_csv(path, parse_dates=["date"]).set_index("date").sort_index()
    df = df[["open", "high", "low", "close", "volume"]].astype(float)
    full = pd.date_range(df.index[0], df.index[-1], freq="D")
    if len(full) != len(df):
        raise ValueError(f"日线不连续：缺 {len(full.difference(df.index))} 天")
    return df


# ---------------------------------------------------------------- 特征（只用 <= 当天的数据）

def compute_features(df: pd.DataFrame, spec: Spec = Spec()) -> pd.DataFrame:
    c = df["close"]
    logret = np.log(c).diff()
    return pd.DataFrame({
        "trend": np.log(c / c.shift(spec.trend_win)),
        "drawdown": c / df["high"].rolling(spec.dd_win).max() - 1,
        "vol": logret.rolling(spec.vol_win).std(),
        "trend365": np.log(c / c.shift(365)),
        "volume_ratio": np.log(df["volume"].rolling(20).mean() / df["volume"].rolling(120).mean()),
    }).replace([np.inf, -np.inf], np.nan)


def barriers(df: pd.DataFrame, H: int, X: float, Y: float, spec: Spec = Spec()):
    """每个起点的上下幅度。fixed：就是 X、Y；vol：X × 当天 20 日波动 × √H（只用 <= 当天的数据）。"""
    if spec.barrier == "fixed":
        return X, Y
    vol20 = np.log(df["close"]).diff().rolling(20).std().to_numpy()
    width = vol20 * np.sqrt(H)
    return X * width, np.minimum(Y * width, 0.99)


def outcomes(df: pd.DataFrame, H: int, X: float, Y: float, spec: Spec = Spec()) -> pd.DataFrame:
    """按规格定上下幅度后的结局。fixed 模式下和 compute_outcomes(df, H, X, Y) 完全一样。"""
    return compute_outcomes(df, H, *barriers(df, H, X, Y, spec))


# ---------------------------------------------------------------- 结局（用 s 之后 H 天，只在 s+H 已发生时有值）

def compute_outcomes(df: pd.DataFrame, H: int, X: float, Y: float) -> pd.DataFrame:
    """对每个日期 s：以 s 的收盘为起点，看 s+1 … s+H 的日线。

    逐日检查，第一次碰线时判定：
      开盘已 >= 上界 → 上先到；开盘已 <= 下界 → 下先到；
      否则 high>=上界 且 low<=下界 → 同日双触；只碰一边 → 那一边先到。
    H 天都没碰 → 都没到。MFE/MAE 观察完整 H 天（碰线后也继续算）。
    s 之后不足 H 根日线 → 全部为 NaN（结局未揭晓，不能用）。
    """
    Xa, Ya = np.asarray(X, float), np.asarray(Y, float)   # 标量，或每个起点一个值（按波动定幅度时）
    if H < 1 or np.nanmin(Xa) <= 0 or not (0 < np.nanmin(Ya) and np.nanmax(Ya) < 1):
        raise ValueError("要求 H>=1, X>0, 0<Y<1")
    o, h, l, c = (df[k].to_numpy() for k in ("open", "high", "low", "close"))
    n = len(df)
    X, Y = np.broadcast_to(Xa, n), np.broadcast_to(Ya, n)
    up, dn = c * (1 + X), c * (1 - Y)
    # 0=未定 1=上先到 2=下先到 3=同日双触 4=都没到（与 LABELS 顺序对应）
    code = np.zeros(n, dtype=int)
    first_day = np.full(n, np.nan)
    max_h = np.full(n, -np.inf)
    min_l = np.full(n, np.inf)

    for k in range(1, H + 1):
        idx = np.arange(n - k)                 # 有第 k 天的起点
        ok, hk, lk = o[idx + k], h[idx + k], l[idx + k]
        max_h[idx] = np.maximum(max_h[idx], hk)
        min_l[idx] = np.minimum(min_l[idx], lk)
        b_up, b_dn = up[idx], dn[idx]
        res = np.select(
            [ok >= b_up, ok <= b_dn, (hk >= b_up) & (lk <= b_dn), hk >= b_up, lk <= b_dn],
            [1, 2, 3, 1, 2], default=0)
        newly = (code[idx] == 0) & (res > 0)
        code[idx[newly]] = res[newly]
        first_day[idx[newly]] = k

    complete = (np.arange(n) <= n - 1 - H) & ~np.isnan(X) & ~np.isnan(Y)
    code[complete & (code == 0)] = 4
    names = np.array([None, "up_first", "down_first", "same_day_both", "neither"], dtype=object)
    out = pd.DataFrame({
        "label": names[code],
        "first_day": first_day,
        "mfe": np.maximum(max_h / c - 1, 0),
        "mae": np.maximum(1 - min_l / c, 0),
    }, index=df.index)
    out.loc[~complete, :] = np.nan
    return out


# ---------------------------------------------------------------- 取样与统计

def space_out(dates: pd.DatetimeIndex, H: int) -> pd.DatetimeIndex:
    """按时间先后，后一个入选日距上一个至少 H 天（未来窗口不重叠）。
    是否保留某天只取决于更早的入选日，不看它后面的日子。"""
    keep, last = [], None
    for d in sorted(dates):
        if last is None or (d - last).days >= H:
            keep.append(d)
            last = d
    return pd.DatetimeIndex(keep)


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (np.nan, np.nan)
    p = k / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (centre - half, centre + half)


def effective_periods(dates: pd.DatetimeIndex) -> float:
    """1 / Σ(各季度占比²)：样本均匀分在 k 个季度 → k；全挤在一个季度 → 1。"""
    if len(dates) == 0:
        return 0.0
    share = pd.Series(dates.to_period("Q")).value_counts(normalize=True)
    return float(1 / (share ** 2).sum())


def class_table(labels: pd.Series) -> pd.DataFrame:
    n = len(labels)
    rows = []
    for lab in LABELS:
        k = int((labels == lab).sum())
        lo, hi = wilson(k, n)
        rows.append({"class": lab, "count": k, "prob": k / n if n else np.nan,
                     "ci_lo": lo, "ci_hi": hi})
    return pd.DataFrame(rows).set_index("class")


# ---------------------------------------------------------------- 主入口

@dataclass
class Result:
    date: pd.Timestamp
    H: int
    X: float
    Y: float
    spec: Spec
    query_state: pd.Series
    analogues: pd.DataFrame          # 相似日明细
    table: pd.DataFrame              # 相似日四类
    base_table: pd.DataFrame         # base rate 四类
    n_pool: int
    eff_periods: float
    paths: pd.DataFrame              # 行=相似日，列=第 0..H 天，收盘归一到 100
    flags: list[str] = field(default_factory=list)
    base_band: pd.DataFrame | None = None   # base rate 样本路径的 P10/P50/P90（行=分位，列=第 0..H 天）
    history: pd.Series | None = None        # 截至查询日的收盘价（画"相似日在哪些年份"用）

    @property
    def reliable(self) -> bool:
        return not any(f.startswith("INSUFFICIENT") for f in self.flags)

    def summary(self) -> str:
        q = self.query_state
        L = [f"查询  {self.date.date()} 收盘   H={self.H} 天   上 +{self.X:.1%}   下 -{self.Y:.1%}",
             f"状态  trend={q.trend:+.3f}   drawdown={q.drawdown:+.3f}   vol={q.vol:.4f}",
             f"相似日  N={len(self.analogues)}   有效季度数≈{self.eff_periods:.1f}   "
             f"(合格历史池 {self.n_pool} 天, base rate 样本 {int(self.base_table['count'].sum())})",
             ""]
        if self.reliable:
            L.append(f"{'':12}{'相似日组  [95% 区间]':<26}{'base rate'}")
            for lab in LABELS:
                r, b = self.table.loc[lab], self.base_table.loc[lab]
                cell = (f"{int(r['count'])}/{len(self.analogues)} = {r['prob']:.0%}"
                        f"  [{r['ci_lo']:.0%}, {r['ci_hi']:.0%}]")
                L.append(f"{LABEL_ZH[lab]:<8}{cell:<30}{b['prob']:.0%}")
            both = self.table.loc["same_day_both", "prob"]
            if both > 0:
                L.append(f"  同日双触若全归一边：上先到范围 {self.table.loc['up_first','prob']:.0%}"
                         f"–{self.table.loc['up_first','prob'] + both:.0%}")
        else:
            L.append("Insufficient historical analogues / low confidence —— 只给计数，不给概率：")
            for lab in LABELS:
                L.append(f"  {LABEL_ZH[lab]:<6}{int(self.table.loc[lab, 'count'])}")
        a = self.analogues
        if len(a):
            L.append("")
            L.append("MFE  P10/P50/P90 = " + " / ".join(f"{v:.1%}" for v in a["mfe"].quantile([.1, .5, .9])))
            L.append("MAE  P10/P50/P90 = " + " / ".join(f"{v:.1%}" for v in a["mae"].quantile([.1, .5, .9])))
            L.append(f"距离  最近 {a['distance'].min():.2f}   入选最远 {a['distance'].max():.2f}")
        if self.flags:
            L.append("")
            L += [f"! {f}" for f in self.flags]
        return "\n".join(L)

    def plot(self, path: str | Path) -> None:
        """四格图：结局概率 / 路径 / MFE-MAE / 相似日在哪些年份。画法全部在 plots.py。"""
        from plots import query_figure, save
        save(query_figure(self), path)



def distance(P: pd.DataFrame, q: pd.Series, how: str = "iqr") -> np.ndarray:
    """历史池每一天到查询状态的距离。缩放全部只用历史池 P。"""
    if how == "iqr":
        iqr = P.quantile(.75) - P.quantile(.25)
        if (iqr <= 0).any():
            raise ValueError(f"某个特征 IQR 为 0：{iqr.to_dict()}")
        z = (P - q) / iqr
    elif how == "rank":                      # 每个特征换成在历史池里的分位数
        z = P.rank(pct=True) - (P < q).mean()
    elif how == "mahal":                     # 考虑特征之间的相关
        d = (P - q).to_numpy()
        inv = np.linalg.inv(np.cov(P.to_numpy(), rowvar=False))
        return np.sqrt(np.einsum("ij,jk,ik->i", d, inv, d))
    else:
        raise ValueError(how)
    return np.sqrt((z ** 2).sum(axis=1)).to_numpy()


def analyze(df: pd.DataFrame, date: str, H: int = 20, X: float = 0.05, Y: float = 0.05,
            spec: Spec = Spec()) -> Result:
    t = pd.Timestamp(date)
    if t not in df.index:
        raise ValueError(f"{t.date()} 不在数据里（数据范围 {df.index[0].date()} ~ {df.index[-1].date()}）")

    # ① 物理截断：从这里开始，engine 只能看到 <= t 的数据
    df = df.loc[:t]

    F = list(spec.features)
    feats = compute_features(df, spec)
    q = feats.loc[t]
    if q[F].isna().any():
        raise ValueError(f"{t.date()} 之前的历史不足，无法计算状态")

    # ② 合格历史池：特征齐全 且 结局已揭晓（s + H <= t，截断后自动成立）
    outc = outcomes(df, H, X, Y, spec)
    pool = feats.join(outc).dropna(subset=F + ["label"])
    if spec.pool_start:
        pool = pool.loc[spec.pool_start:]
    if len(pool) < 50:
        raise ValueError(f"合格历史池只有 {len(pool)} 天，太少")

    # ⑤ base rate：全部合格历史日，同样隔 H 天（不受下面 regime 过滤影响）
    base_dates = space_out(pool.index, H)
    base_table = class_table(pool.loc[base_dates, "label"])

    # 可选：只在同一市场阶段里找相似日
    if spec.regime == "trend_sign":
        pool = pool[np.sign(pool["trend"]) == np.sign(q["trend"])]
    elif spec.regime == "vol_tercile":
        cuts = pool["vol"].quantile([1 / 3, 2 / 3]).to_numpy()
        pool = pool[np.digitize(pool["vol"], cuts) == np.digitize(q["vol"], cuts)]

    # ③ 距离（尺度只用历史池）
    pool = pool.assign(distance=distance(pool[F], q[F], spec.distance))

    # ④ 最近的 top_frac（或 top_k）→ 按时间隔 H 天
    if spec.top_k:
        cand = pool["distance"].nsmallest(spec.top_k).index
    else:
        cut = pool["distance"].quantile(spec.top_frac)
        cand = pool.index[pool["distance"] <= cut]
    chosen = space_out(cand, H)
    analogues = pool.loc[chosen].copy()

    # ⑥ 路径：每个相似日之后 0..H 天的收盘，归一到 100
    pos = df.index.get_indexer(chosen)
    close = df["close"].to_numpy()
    paths = pd.DataFrame([close[p:p + H + 1] / close[p] * 100 for p in pos],
                         index=chosen, columns=range(H + 1))
    bpos = df.index.get_indexer(base_dates)
    base_band = pd.DataFrame([close[p:p + H + 1] / close[p] * 100 for p in bpos],
                             columns=range(H + 1)).quantile([.1, .5, .9])

    eff = effective_periods(chosen)
    flags = []
    if len(analogues) < spec.min_n:
        flags.append(f"INSUFFICIENT: N={len(analogues)} < {spec.min_n}")
    if eff < spec.min_eff_periods:
        flags.append(f"INSUFFICIENT: 有效季度数 {eff:.1f} < {spec.min_eff_periods}")
    for f in F:
        pct = (pool[f] < q[f]).mean()
        if pct < 0.01 or pct > 0.99:
            flags.append(f"EXTREME: {f}={q[f]:+.3f} 在历史池第 {pct:.1%} 分位，相似日可能并不相似")

    return Result(date=t, H=H, X=X, Y=Y, spec=spec, query_state=q,
                  analogues=analogues[F + ["distance", "label", "first_day", "mfe", "mae"]],
                  table=class_table(analogues["label"]), base_table=base_table,
                  n_pool=len(pool), eff_periods=eff, paths=paths, flags=flags,
                  base_band=base_band, history=df["close"])


def main(argv=None):
    ap = argparse.ArgumentParser(description="BTC conditional path engine")
    ap.add_argument("--data", default="data/btcusd_daily.csv")
    ap.add_argument("--date", required=True, help="查询日 YYYY-MM-DD（用该日 UTC 收盘后的状态）")
    ap.add_argument("--horizon", type=int, default=20)
    ap.add_argument("--up", type=float, default=0.05, help="上涨幅度，0.05 = 5%%")
    ap.add_argument("--down", type=float, default=0.05, help="下跌幅度，0.05 = 5%%")
    ap.add_argument("--plot", help="路径图输出路径（png）")
    ap.add_argument("--csv", help="相似日明细输出路径（csv）")
    a = ap.parse_args(argv)

    try:
        r = analyze(load_data(a.data), a.date, a.horizon, a.up, a.down)
    except ValueError as e:
        raise SystemExit(f"无法分析：{e}")
    print(r.summary())
    if a.plot:
        r.plot(a.plot)
        print(f"\n图: {a.plot}")
    if a.csv:
        r.analogues.to_csv(a.csv)
        print(f"明细: {a.csv}")


if __name__ == "__main__":
    main()
