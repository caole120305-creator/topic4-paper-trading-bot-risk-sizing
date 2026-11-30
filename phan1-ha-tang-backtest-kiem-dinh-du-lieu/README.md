# Phần 1: Hạ tầng backtest, bộ chỉ số chuẩn và kiểm định dữ liệu đầu vào (H1)

- Xây dựng khung kiểm thử BacktestEngine và bộ 8 chỉ số đánh giá danh mục làm chuẩn so sánh chung cho cả nhóm.
- Kiểm định giả thuyết H1: dữ liệu giá adjustment='raw' của bài báo làm méo đường trung bình động sau chia tách cổ phiếu, dẫn đến tín hiệu giả.
- Đối chiếu chiến lược MA20/50 với Buy & Hold trên dữ liệu giá điều chỉnh toàn phần (all).
- Dữ liệu: 5 cổ phiếu (AAPL, TSLA, NVDA, GOOGL, MSFT), Train 2020–2022, Test 2023–15/11/2026.
