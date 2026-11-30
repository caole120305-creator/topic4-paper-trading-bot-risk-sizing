import os
from dotenv import load_dotenv
load_dotenv()
API_KEY=os.getenv("APCA_API_KEY_ID","").strip()
API_SECRET=os.getenv("APCA_API_SECRET_KEY","").strip()
PAPER=True
WATCHLIST=["AAPL","MSFT","NVDA","TSLA","GOOGL"]
FAST_MA=20
SLOW_MA=50
RSI_PERIOD=14
ORDER_QTY=1
MAX_POSITION_QTY = 3
