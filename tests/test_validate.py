"""打分测试：手算小例子和已知答案的模拟数据。"""
import numpy as np
import pandas as pd
import pytest

from validate import dir_q, per_query_scores, replay, skill, summarize


def one_query(m, b, realized):
    row = {"refused": False, "n": 30, "realized": realized}
    for lab, p in zip(["up_first", "down_first", "neither", "same_day_both"], m):
        row[f"m_{lab}"] = p
    for lab, p in zip(["up_first", "down_first", "neither", "same_day_both"], b):
        row[f"b_{lab}"] = p
    return row


def test_dir_q():
    assert dir_q(0.43, 0.48) == pytest.approx(0.43 / 0.91)
    assert dir_q(0.0, 0.0) == 0.5


def test_brier_by_hand():
    # 相似法 q=0.6, base q=0.5，结局上先到：方向 Brier 0.16 vs 0.25
    q = pd.DataFrame([one_query([.6, .4, 0, 0], [.5, .5, 0, 0], "up_first")],
                     index=pd.DatetimeIndex(["2020-01-01"]))
    s = per_query_scores(q)
    assert s["dir_m"].iloc[0] == pytest.approx(0.16)
    assert s["dir_b"].iloc[0] == pytest.approx(0.25)
    assert skill(s) == pytest.approx(1 - 0.16 / 0.25)


def test_neither_is_excluded_from_direction_but_scored_in_four_class():
    q = pd.DataFrame([one_query([.5, .5, 0, 0], [.4, .4, .2, 0], "neither")],
                     index=pd.DatetimeIndex(["2020-01-01"]))
    s = per_query_scores(q)
    assert np.isnan(s["dir_m"].iloc[0])
    assert s["four_m"].iloc[0] == pytest.approx(.25 + .25 + 1)
    assert s["four_b"].iloc[0] == pytest.approx(.16 + .16 + .64)


def test_perfect_forecaster_has_skill_one():
    rows = [one_query([1, 0, 0, 0], [.5, .5, 0, 0], "up_first"),
            one_query([0, 1, 0, 0], [.5, .5, 0, 0], "down_first")]
    s = per_query_scores(pd.DataFrame(rows, index=pd.date_range("2020-01-01", periods=2)))
    assert skill(s) == pytest.approx(1.0)


# ---------------------------------------------------------------- 已知答案：模拟数据

def synth(n, seed, signal):
    """signal=False：纯随机游走，状态里没有任何方向信息。
    signal=True：离 20 日高点回撤超过 10% 时有正漂移，否则略负 —— 回撤特征带有方向信息。"""
    rng = np.random.default_rng(seed)
    c = np.empty(n)
    c[0] = 100
    hi = [100.0]
    for i in range(1, n):
        dd = c[i - 1] / max(hi[-20:]) - 1
        mu = (0.02 if dd < -0.10 else -0.004) if signal else 0.0
        c[i] = c[i - 1] * np.exp(rng.normal(mu, 0.025))
        hi.append(c[i] * np.exp(abs(rng.normal(0, 0.01))))
    o = np.r_[100, c[:-1]]
    h = np.maximum(np.maximum(o, c), np.array(hi))
    l = np.minimum(o, c) * np.exp(-np.abs(rng.normal(0, 0.01, n)))
    return pd.DataFrame({"open": o, "high": h, "low": l, "close": c, "volume": 1.0},
                        index=pd.date_range("2010-01-01", periods=n))


def mean_skill(signal):
    out = []
    for seed in range(3):
        df = synth(3500, seed, signal)
        s = per_query_scores(replay(df, df.index[400::5], 20, .05, .05))
        out.append(summarize(s.iloc[::4], 200, 0)["方向技能分"])
    return float(np.mean(out))


@pytest.mark.slow
def test_no_signal_gives_no_skill():
    # 没有信息时，相似法因为样本少、噪声大，期望略差于 base rate，不应出现假优势
    assert mean_skill(False) < 0.02


@pytest.mark.slow
def test_planted_signal_is_detected():
    assert mean_skill(True) > 0.05
