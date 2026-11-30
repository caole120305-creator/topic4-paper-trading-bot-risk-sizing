# Paper Trading Bot - Phan 4

## Cai dat (Windows PowerShell)
```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
Copy-Item .env.example .env
```
Mo `.env`, dien API key va secret cua **Alpaca Paper Trading**. Khong chia se file nay.

## Chay
```powershell
python bot.py
python diversification_analysis.py
python slippage_analysis.py
python performance_report.py
```
Bot su dung MA20/MA50 va RSI14, chi gui lenh tren tai khoan paper (`paper=True`). Mac dinh danh gia mot lan; `python bot.py --loop --interval 86400` de lap lai moi ngay. Khong nen lap moi phut voi tin hieu khung ngay.

## Dau ra
Cac file CSV va PNG duoc tao trong `results/`: trades, equity curve, heatmap tuong quan, bang da dang hoa, slippage va bao cao hieu suat.

## Luu y
- Chi dung khoa Alpaca Paper Trading, khong dung tai khoan live.
- Lenh market co the khop khac gia tham chieu. `trades.csv` luu gia dong cua tham chieu va order ID, khong phai gia khop lenh thuc te.
- Slippage 0%, 0.05%, 0.10% la kich ban chi phi uoc tinh tren tung chieu lenh.
- Chi so Sharpe/Drawdown can nhieu moc equity theo thoi gian; vai lan chay khong du de ket luan.
- Du lieu danh muc lay tu Yahoo Finance; ket qua qua khu khong bao dam tuong lai.
