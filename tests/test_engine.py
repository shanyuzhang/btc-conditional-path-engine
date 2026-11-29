"""Engine 测试：触线判定的各种情形，以及不偷看未来。"""
import numpy as np
import pandas as pd
import pytest

from engine import analyze, compute_outcomes, space_out


def bars(rows, start="2020-01-01"):
    """rows: [(open, high, low, close), ...]"""
    idx = pd.date_range(start, periods=len(rows), freq="D")
    return pd.DataFrame(rows, columns=["open", "high", "low", "close"], index=idx).assign(volume=1.0)


def label_of(rows, H=3, X=0.05, Y=0.05):
    return compute_outcomes(bars(rows), H, X, Y).iloc[0]


# 起点收盘 100，上界 105，下界 95
START = (100, 100, 100, 100)


def test_up_first_then_down_still_up():
    r = label_of([START, (100, 103, 99, 101), (101, 106, 100, 104), (104, 104, 90, 92)])
    assert r.label == "up_first" and r.first_day == 2
    assert r.mfe == pytest.approx(0.06) and r.mae == pytest.approx(0.10)  # MAE 看完整 H 天


def test_down_first():
    assert label_of([START, (100, 101, 94, 95), (95, 110, 95, 109), (109, 109, 108, 108)]).label == "down_first"


def test_same_day_both():
    assert label_of([START, (100, 106, 94, 100), (100, 100, 100, 100), (100, 100, 100, 100)]).label == "same_day_both"


def test_gap_open_above_counts_up_even_if_low_breaks():
    assert label_of([START, (106, 107, 90, 92), (92, 92, 92, 92), (92, 92, 92, 92)]).label == "up_first"


def test_exact_touch_counts():
    assert label_of([START, (100, 105, 99, 100), (100, 100, 100, 100), (100, 100, 100, 100)]).label == "up_first"


def test_neither():
    r = label_of([START, (100, 104, 96, 100), (100, 104, 96, 100), (100, 104, 96, 100)])
    assert r.label == "neither" and np.isnan(r.first_day)


def test_incomplete_window_is_nan():
    out = compute_outcomes(bars([START, (100, 104, 96, 100), (100, 104, 96, 100)]), 3, .05, .05)
    assert out["label"].isna().all()


def test_space_out_keeps_gap():
    d = pd.DatetimeIndex(["2020-01-01", "2020-01-02", "2020-01-20", "2020-01-21", "2020-02-15"])
    assert list(space_out(d, 20).strftime("%m-%d")) == ["01-01", "01-21", "02-15"]


# ---------------------------------------------------------------- 不偷看未来

@pytest.fixture(scope="module")
def walk():
    rng = np.random.default_rng(0)
    n = 1500
    c = 100 * np.exp(np.cumsum(rng.normal(0, 0.03, n)))
    o = np.r_[100, c[:-1]]
    h = np.maximum(o, c) * np.exp(np.abs(rng.normal(0, 0.01, n)))
    l = np.minimum(o, c) * np.exp(-np.abs(rng.normal(0, 0.01, n)))
    return bars(list(zip(o, h, l, c)), start="2015-01-01")


def test_truncation_and_future_perturbation_do_not_change_result(walk):
    t = walk.index[1000]
    full = analyze(walk, t, H=20, X=.05, Y=.05)
    cut = analyze(walk.loc[:t], t, H=20, X=.05, Y=.05)
    noisy = walk.copy()
    noisy.loc[noisy.index > t, ["open", "high", "low", "close"]] *= 3.0
    pert = analyze(noisy, t, H=20, X=.05, Y=.05)
    for r in (cut, pert):
        pd.testing.assert_frame_equal(full.analogues, r.analogues)
        pd.testing.assert_frame_equal(full.base_table, r.base_table)


def test_analogues_resolved_before_query_and_non_overlapping(walk):
    t = walk.index[1000]
    r = analyze(walk, t, H=20, X=.05, Y=.05)
    d = r.analogues.index
    assert ((t - d).days >= 20).all()          # s + H <= t
    assert (np.diff(d.values).astype("timedelta64[D]").astype(int) >= 20).all()
    assert r.table["count"].sum() == len(d)    # 四类互斥、合计 = N


# ---- 敏感性分析用到的开关

def test_vol_barrier_matches_fixed_when_width_given():
    """按波动定幅度：把每天的幅度算出来再传给 compute_outcomes，结果应一致。"""
    from engine import Spec, barriers, outcomes
    rng = np.random.default_rng(1)
    c = 100 * np.exp(np.cumsum(rng.normal(0, 0.03, 200)))
    df = pd.DataFrame({"open": c, "high": c * 1.01, "low": c * 0.99, "close": c, "volume": 1.0},
                      index=pd.date_range("2020-01-01", periods=200))
    spec = Spec(barrier="vol")
    X, Y = barriers(df, 10, 1.0, 1.0, spec)
    assert np.isnan(X[:20]).all() and (X[25:] > 0).all()           # 前 20 天没有波动 → 不给结局
    a = outcomes(df, 10, 1.0, 1.0, spec)
    assert a["label"].iloc[:20].isna().all()
    b = compute_outcomes(df, 10, X, Y)
    pd.testing.assert_frame_equal(a, b)


def test_variants_do_not_look_ahead():
    """每种变体都不能用到 t 之后：改掉 t 之后的价格，结果不变。"""
    from dataclasses import replace
    from engine import Spec, load_data
    df = load_data("data/btcusd_daily.csv")
    t = "2019-06-30"
    changed = df.copy()
    changed.loc["2019-07-01":, ["open", "high", "low", "close"]] *= 3
    changed.loc["2019-07-01":, "volume"] *= 7
    for spec in [replace(Spec(), distance="mahal"), replace(Spec(), distance="rank"),
                 replace(Spec(), regime="vol_tercile"), replace(Spec(), regime="trend_sign"),
                 replace(Spec(), features=("trend", "drawdown", "vol", "trend365", "volume_ratio")),
                 replace(Spec(), barrier="vol"), replace(Spec(), top_k=50)]:
        X = 1.0 if spec.barrier == "vol" else 0.05
        a, b = analyze(df, t, 20, X, X, spec), analyze(changed, t, 20, X, X, spec)
        pd.testing.assert_frame_equal(a.table, b.table)
        pd.testing.assert_frame_equal(a.analogues, b.analogues)
