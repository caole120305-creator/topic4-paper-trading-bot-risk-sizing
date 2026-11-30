import os,pandas as pd,yfinance as yf,matplotlib.pyplot as plt
os.makedirs("results",exist_ok=True)
groups={"Big_Tech":["AAPL","GOOGL","MSFT","TSLA","NVDA"],"Diversified":["AAPL","JNJ","PG","JPM","XOM"]}
tickers=sorted(set(sum(groups.values(),[])))
raw=yf.download(tickers,start="2023-01-01",auto_adjust=True,progress=False)
if raw.empty: raise RuntimeError("Khong tai duoc du lieu Yahoo Finance")
prices=raw["Close"]; returns=prices.pct_change().dropna(); rows=[]
for name,t in groups.items():
 x=returns[t].dropna(); corr=x.corr()
 mask=~pd.DataFrame([[i==j for j in range(len(t))] for i in range(len(t))],index=t,columns=t)
 avg=corr.where(mask).stack().mean(); pr=x.mean(axis=1)
 rows.append({"portfolio":name,"average_pairwise_correlation":avg,"annualized_volatility":pr.std()*252**0.5,"annualized_return":(1+pr).prod()**(252/len(pr))-1})
 corr.to_csv(f"results/{name.lower()}_correlation.csv")
 plt.figure(figsize=(7,5)); plt.imshow(corr,vmin=-1,vmax=1,cmap="coolwarm"); plt.colorbar(label="Correlation")
 plt.xticks(range(len(t)),t,rotation=35); plt.yticks(range(len(t)),t); plt.title(name); plt.tight_layout(); plt.savefig(f"results/{name.lower()}_heatmap.png"); plt.close()
out=pd.DataFrame(rows); out.to_csv("results/diversification_summary.csv",index=False); print(out.to_string(index=False))
