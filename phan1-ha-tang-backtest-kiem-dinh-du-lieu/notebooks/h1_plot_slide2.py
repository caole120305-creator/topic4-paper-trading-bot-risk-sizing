import pandas as pd
import matplotlib.pyplot as plt

def load(sym, adj):
    return pd.read_parquet(f"data/{sym}_{adj}.parquet")["close"]

sym, d0, w = "NVDA", pd.Timestamp("2021-07-20", tz="UTC"), 50
raw, adj = load(sym, "raw"), load(sym, "split")
sl = slice(d0 - pd.Timedelta(days=120), d0 + pd.Timedelta(days=120))

fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharex=True)
for ax, s, name in [(axes[0], raw, "RAW"), (axes[1], adj, "SPLIT-ADJUSTED")]:
    ax.plot(s.loc[sl], alpha=.4, label="Giá")
    ax.plot(s.rolling(20).mean().loc[sl], label="MA20")
    ax.plot(s.rolling(w).mean().loc[sl], label=f"MA{w}")
    ax.axvline(d0, ls="--", c="gray")
    ax.set_title(f"NVDA ({name})")
    ax.legend()
plt.tight_layout()
plt.savefig("notebooks/slide2_nvda.png", dpi=200)