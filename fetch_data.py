"""下载 Bitstamp BTC/USD 日线（UTC 切日）。→ data/"""
import hashlib
import json
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

URL = ("https://www.bitstamp.net/api/v2/ohlc/btcusd/"
       "?step=86400&limit=1000&start={start}&exclude_current_candle=true")
FIRST_TS = 1313625600  # 2011-08-18 00:00 UTC，Bitstamp 日线最早一根
DAY = 86400


def fetch_all():
    rows, start = [], FIRST_TS
    while True:
        with urllib.request.urlopen(URL.format(start=start), timeout=30) as r:
            batch = json.load(r)["data"]["ohlc"]
        if not batch:
            break
        rows.extend(batch)
        last = int(batch[-1]["timestamp"])
        if len(batch) < 1000:
            break
        start = last + DAY
        time.sleep(0.5)
    return rows


def main(out_dir="data"):
    out = Path(out_dir)
    out.mkdir(exist_ok=True)
    rows = fetch_all()
    fetched_at = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    raw_path = out / "bitstamp_btcusd_1d_raw.json"
    raw_path.write_text(json.dumps({"fetched_at_utc": fetched_at, "source": URL, "ohlc": rows}))

    seen, lines = set(), ["date,open,high,low,close,volume"]
    for r in rows:
        ts = int(r["timestamp"])
        if ts in seen:
            continue
        seen.add(ts)
        d = datetime.fromtimestamp(ts, timezone.utc).strftime("%Y-%m-%d")
        lines.append(f"{d},{r['open']},{r['high']},{r['low']},{r['close']},{r['volume']}")
    csv_path = out / "btcusd_daily.csv"
    csv_path.write_text("\n".join(lines) + "\n")

    sha = hashlib.sha256(raw_path.read_bytes()).hexdigest()
    print(f"rows={len(lines) - 1}  {lines[1][:10]} -> {lines[-1][:10]}  fetched_at={fetched_at}")
    print(f"raw sha256={sha}")


if __name__ == "__main__":
    main()
