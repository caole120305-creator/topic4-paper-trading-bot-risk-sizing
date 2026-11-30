
from src.alpaca_client import AlpacaClient


def main():
    print("DANG KIEM TRA KET NOI ALPACA...")

    alpaca = AlpacaClient()
    result = alpaca.check_connection()

    if result["connected"]:
        print("\nKET NOI THANH CONG!")
        print("Account status:", result["status"])
        print("Currency:", result["currency"])
        print("Cash:", result["cash"])
        print("Buying power:", result["buying_power"])
        print("Portfolio value:", result["portfolio_value"])
    else:
        print("\nKET NOI THAT BAI!")
        print("Error:", result["error"])


if __name__ == "__main__":
    main()
