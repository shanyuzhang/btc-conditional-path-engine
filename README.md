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

## 阅读顺序

核心是 `engine.py`，整个方法都在这一个文件里。其余文件都是在检验它，第一次看代码建议从它读起，再按下表往下看。

| 顺序 | 文件 | 做什么 |
|---|---|---|
| 1 | **`engine.py`（核心）** | 把数据截断到查询日，算趋势、回撤、波动三个特征，找距离最近的 10% 历史日并隔开 H 天，给每个日子标出先碰 +X% 还是 −Y%，输出相似日和 base rate 的概率、区间、MFE/MAE、路径，样本不够时拒报 |
| 2 | `validate.py` | 在过去每个查询日调用 engine，和后来的实际结局对照打分（Brier 技能分），用按季度分块的 bootstrap 算 95% 区间；分开发期、检验期和合并三种 |
| 3 | `sensitivity.py` | 按事先锁定的清单，把主规格每次只改一处，跑 23 种相似定义，外加逐年去掉一年、去掉极端行情两项检查 |
| 4 | `crosscheck.py` | 把 Bitstamp 和 Coinbase 逐日对比价格、特征和结局标签，再用同一规格在两边各跑一次打分 |
| 5 | `source_gap.py` | 一次只把一样东西从 Bitstamp 换成 Coinbase，拆出两家技能分的差别从哪来 |
| 6 | `ci_check.py` | 把真实日线切段打乱重拼成假历史，在上面跑同样的流程，检查 95% 区间盖住真实值的比例 |
| 7 | `qc.py` | 数据质检，列出缺日、K 线矛盾、零成交量和大涨大跌的日子，只记录不修改 |
| 8 | `plots.py`、`make_figures.py` | 前者只管画法和样式，后者读已有结果生成全部图 |
| | `run_all.py` | 按上面的逻辑把测试和所有步骤一次跑完 |

其他文件和文件夹：

| 位置 | 内容 |
|---|---|
| `fetch_data.py`、`fetch_coinbase.py` | 重新下载数据，`run_all.py` 不调用 |
| `specs/` | 锁定的规格文件和锁定记录 |
| `data/` | Bitstamp 和 Coinbase 日线快照（原始 JSON 和整理后的 CSV） |
| `tests/` | 单元测试，包括检查 engine 不偷看未来的测试 |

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
