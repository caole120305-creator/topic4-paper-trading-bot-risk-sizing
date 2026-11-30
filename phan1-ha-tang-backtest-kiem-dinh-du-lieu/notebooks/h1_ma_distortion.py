import pandas as pd

def load(sym, adj):
    return pd.read_parquet(f"data/{sym}_{adj}.parquet")["close"]

SPLITS = {
    "AAPL": ["2020-08-31"],
    "TSLA": ["2020-08-31", "2022-08-25"],
    "NVDA": ["2021-07-20", "2024-06-10"],
    "GOOGL": ["2022-07-18"],
    "MSFT": [],
}

def window_affected(sym, window):
    """Số phiên nằm trong cửa sổ MA sau mỗi split (window-1 phiên mỗi split)."""
    idx = load(sym, "raw").index
    flagged = pd.Series(False, index=idx)
    for d in SPLITS[sym]:
        pos = idx.get_indexer([pd.Timestamp(d, tz="UTC")], method="bfill")[0]
        flagged.iloc[pos : pos + window - 1] = True
    return int(flagged.sum())

def state_flips(sym, short, long):
    """Số phiên mà trạng thái 'MA ngắn > MA dài' khác nhau giữa raw và split."""
    r, s = load(sym, "raw"), load(sym, "split")
    st_raw = r.rolling(short).mean() > r.rolling(long).mean()
    st_adj = s.rolling(short).mean() > s.rolling(long).mean()
    valid = r.rolling(long).mean().notna()
    return int((st_raw != st_adj)[valid].sum()), int(valid.sum())

for sym in SPLITS:
    for w in (20, 50, 100, 200):
        n = window_affected(sym, w)
        print(f"{sym} MA{w}: {n} phiên trong cửa sổ split ({n/1979:.1%})")
    f, tot = state_flips(sym, 20, 50)
    print(f"{sym} cặp MA20/50: {f}/{tot} phiên đảo trạng thái raw vs split")