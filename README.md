# BTC Conditional Path Engine

输入一个日期、观察天数 H、上涨幅度 X、下跌幅度 Y，engine 在这一天以前的历史里找市场状态相似的日子，统计它们之后 H 天先碰到 +X% 还是先碰到 −Y%，并和 base rate 对照。只用查询日及以前的数据。

## 安装

Python 3.10 以上。

```bash
pip install -r requirements.txt
```

## 一键复现

```bash
python run_all.py
```

依次跑测试、数据质检、开发期和检验期回放、合并成绩、敏感性分析、Coinbase 交叉核对、95% 区间检查和画图，结果写到 `out/`。完整版在一台普通笔记本上约 5 分钟，其中 600 次模拟占一半；只想确认能跑通可以用

```bash
python run_all.py --quick
```

`--quick` 只把区间检查减到 60 次模拟，其余步骤和完整版一样。

## 单次查询

```bash
python engine.py --date 2026-09-17 --horizon 20 --up 0.05 --down 0.05 --plot out/q.png
```

在 Python 里调用：

```python
from engine import load_data, analyze
r = analyze(load_data("data/btcusd_daily.csv"), "2026-09-17", H=20, X=0.05, Y=0.05)
print(r.summary())
r.plot("out/q.png")
```

## 文件

| 文件 | 作用 |
|---|---|
| `engine.py` | 特征、相似日、结局标签、输出 |
| `validate.py` | walk-forward 回放和打分（dev / test / pooled） |
| `sensitivity.py` | 23 种相似定义的敏感性分析 |
| `crosscheck.py`、`source_gap.py` | Bitstamp 和 Coinbase 的交叉核对与差别拆解 |
| `ci_check.py` | 用打乱重拼的假历史检查 95% 区间 |
| `qc.py` | 数据质检 |
| `plots.py`、`make_figures.py` | 画图 |
| `run_all.py` | 一键复现 |
| `fetch_data.py`、`fetch_coinbase.py` | 重新下载数据（`run_all.py` 不调用） |
| `specs/` | 锁定的规格文件和锁定记录 |
| `data/` | Bitstamp 和 Coinbase 日线快照（原始 JSON 和整理后的 CSV） |
| `tests/` | 单元测试 |

## 数据

- 主数据：Bitstamp BTC/USD 现货日线，UTC 零点切日，2011-08-18 到 2026-11-24。
- 交叉核对：Coinbase BTC-USD 日线，2015-07-20 起。

复现用的是 `data/` 里的快照。重新下载会多出新的日子，结果会和报告里的数字略有不同。

## 规格锁定

检验期（2023 年起）的规格 `specs/spec_v1.json` 和敏感性清单 `specs/spec_sensitivity.json` 都在运行前锁定，SHA-256 和时间记在 `specs/LOCK.txt`。可以这样核对：

```bash
shasum -a 256 specs/*.json
```

## 字体

图里的中文在 macOS 上用宋体。其他系统会退回系统自带的中文字体，没有中文字体时中文可能显示成方框，不影响计算结果。
