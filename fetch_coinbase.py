"""下载 Coinbase BTC-USD 日线（UTC 切日），只用于交叉核对。→ data/"""
import hashlib
import json
import time
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path

URL = ("https://api.exchange.coinbase.com/products/BTC-USD/candles"
       "?granularity=86400&start={start}&end={end}")
FIRST = datetime(2015, 1, 1, tzinfo=timezone.utc)   # Coinbase BTC-USD 2015 年才开始交易，之前返回空
STEP = timedelta(days=299)


def get(url):
    req = urllib.request.Request(url, headers={"User-Agent": "research-script"})
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.load(r)


def fetch_all():
    today = datetime.now(timezone.utc).replace(hour=0, minute=0, second=0, microsecond=0)
    last_closed = today - timedelta(days=1)            # 最近一根完整的日线
    rows, start = [], FIRST
    while start <= last_closed:
        end = min(start + STEP, last_closed)
        rows += get(URL.format(start=start.isoformat(), end=end.isoformat()))
        start = end + timedelta(days=1)
        time.sleep(0.4)
    return rows, last_closed


def main(out_dir="data"):
    out = Path(out_dir)
    out.mkdir(exist_ok=True)
    rows, last_closed = fetch_all()
    fetched_at = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    raw_path = out / "coinbase_btcusd_1d_raw.json"
    raw_path.write_text(json.dumps({"fetched_at_utc": fetched_at, "source": URL,
                                    "format": "[time, low, high, open, close, volume]", "candles": rows}))

    by_day = {}
    for t, low, high, open_, close, vol in rows:      # 接口顺序：time, low, high, open, close, volume
        d = datetime.fromtimestamp(t, timezone.utc)
        if d <= last_closed:
            by_day[d.strftime("%Y-%m-%d")] = (open_, high, low, close, vol)
    lines = ["date,open,high,low,close,volume"] + [
        f"{d},{o},{h},{l},{c},{v}" for d, (o, h, l, c, v) in sorted(by_day.items())]
    (out / "coinbase_btcusd_daily.csv").write_text("\n".join(lines) + "\n")
    sha = hashlib.sha256(raw_path.read_bytes()).hexdigest()
    print(f"rows={len(lines) - 1}  {lines[1][:10]} -> {lines[-1][:10]}  fetched_at={fetched_at}")
    print(f"raw sha256={sha}")


if __name__ == "__main__":
    main()
