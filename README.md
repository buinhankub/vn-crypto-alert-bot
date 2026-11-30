# Bot Cảnh Báo Tự Động Chứng Khoán Việt Nam & Crypto 24/7 (GitHub Actions + Telegram)

Phần mềm chạy ngầm hoàn toàn tự động **miễn phí trên GitHub Actions** (không cần mở ứng dụng, không cần treo máy tính), định kỳ **15–30 phút/lần** lấy dữ liệu thị trường thực từ **Chứng khoán Việt Nam** (VNDirect / DNSE-Entrade) và **Binance Crypto** (`data-api.binance.vision` — không bị chặn IP Mỹ HTTP 451).

Hễ phát hiện mã đạt **3/3 Vùng Đáy**, **3/3 Vùng Đỉnh** hoặc dấu hiệu **Call Margin chéo tràn ngập thị trường**, bot tự động bắn thông báo đẩy về **Telegram** trên iPhone/Android của bạn.

---

## 1. Cơ chế cảnh báo

### 🟢 Tín hiệu 3/3 Vùng Đáy (Quá bán cực đại)
Một mã chỉ phát cảnh báo khi đạt đủ **cả 3 tiêu chí**:
1. **Động lượng quá bán sâu**: `RSI(14) <= 30` (CKVN) hoặc `<= 28` (Crypto).
2. **Giá xuyên/chạm vùng đáy Bollinger Bands & chiết khấu sâu**: `BB %B <= 0.08` (hoặc cách `EMA20 <= -5%`).
3. **Tín hiệu hấp thụ / đảo chiều**: Khối lượng bùng nổ `>= 1.4x MA20` (CKVN) / `>= 1.6x MA20` (Crypto), **hoặc** nến rút chân dưới dài `>= 30%`, **hoặc** xuất hiện phân kỳ dương RSI.

### 🔴 Tín hiệu 3/3 Vùng Đỉnh (Quá mua cực đại)
1. **Động lượng quá mua nóng**: `RSI(14) >= 72` (CKVN) hoặc `>= 75` (Crypto).
2. **Giá bứt vượt dải trên Bollinger Bands**: `BB %B >= 0.95` (hoặc kéo dãn trên `EMA20 >= +6%`).
3. **Áp lực phân phối đỉnh**: Khối lượng phân phối đột biến `>= 1.4x–1.6x MA20`, **hoặc** râu nến trên xả dài `>= 30%`, **hoặc** phân kỳ âm RSI.

### 🚨 Cảnh báo Call Margin Chéo toàn thị trường
- **Chứng khoán Việt Nam**: Kích hoạt khi `VNINDEX` hoặc `VN30` giảm sâu (`<= -2.2%`) kèm tỷ lệ cổ phiếu trong rổ VN30 + nhóm nhạy margin (Chứng khoán, BĐS, Thép) giảm sâu (`<= -4.5%`) hoặc **sàn/cận sàn** (`<= -6.3%`) lan rộng, kết hợp thanh khoản bán giải chấp tăng vọt (`>= 1.35x MA20`).
- **Crypto (Binance)**: Kích hoạt khi `BTCUSDT` sập mạnh (`<= -3%` trong 1h hoặc `<= -6%` trong 24h) kéo theo `>= 55%` rổ Altcoin chính bị xả sâu (`<= -7.5%/24h`) với khối lượng thanh lý đột biến.

---

## 2. Hướng dẫn cài đặt miễn phí trong 5 phút

### Bước 1: Tạo Bot Telegram & lấy `Chat ID`
1. Mở Telegram trên iPhone/Android, tìm **@BotFather**, nhắn `/newbot` và làm theo hướng dẫn để nhận **`TELEGRAM_BOT_TOKEN`** (dạng `123456789:ABCdef...`).
2. Nhấn vào đường link bot vừa tạo và bấm **Start** (quan trọng để bot có quyền nhắn tin cho bạn).
3. Tìm **@userinfobot** (hoặc **@RawDataBot**), bấm **Start** để lấy **`TELEGRAM_CHAT_ID`** (dãy số ID của bạn).

### Bước 2: Đưa mã nguồn lên GitHub
1. Tạo một tài khoản miễn phí tại [GitHub](https://github.com/) và bấm **New repository** (ví dụ đặt tên `vn-crypto-alert-bot`).
   - **Khuyên dùng Public repository**: [GitHub Actions miễn phí không giới hạn phút chạy](https://docs.github.com/billing/managing-billing-for-github-actions/about-billing-for-github-actions) cho repo Public (mã token Telegram được lưu bảo mật tuyệt đối trong **GitHub Secrets**, không bao giờ lộ ra ngoài).
   - **Nếu chọn Private repository**: gói miễn phí có **2.000 phút/tháng**. Hãy mở tệp `.github/workflows/market_alert_bot.yml` và đổi dòng `cron: '*/15 * * * *'` thành `cron: '*/30 * * * *'` (chạy mỗi 30 phút = ~1.440 lần/tháng, vừa khít hạn mức miễn phí).
2. Giải nén tệp ZIP và tải toàn bộ thư mục (giữ nguyên thư mục ẩn `.github/workflows/market_alert_bot.yml`) lên repository đó.

### Bước 3: Thêm bảo mật Telegram vào GitHub Secrets
1. Vào repository trên GitHub → chọn **Settings** → **Secrets and variables** → **Actions** → bấm **New repository secret**.
2. Tạo 2 secret sau:
   - Name: `TELEGRAM_BOT_TOKEN` → Value: dán token từ BotFather.
   - Name: `TELEGRAM_CHAT_ID` → Value: dán Chat ID của bạn.

### Bước 4: Bật & Chạy thử ngay lập tức
1. Vào tab **Actions** trên GitHub → chọn workflow **Market Alert Bot (VN Stock & Crypto 24/7)**.
2. Bấm **Run workflow** → chọn `test_telegram: true` → bấm **Run workflow**.
3. Sau khoảng 30–45 giây, điện thoại của bạn sẽ nhận được tin nhắn `✅ KẾT NỐI BOT THÀNH CÔNG` từ Telegram! Từ lúc này, bot sẽ tự chạy ngầm 24/7.

---

## 3. Tùy chỉnh danh mục & ngưỡng cảnh báo
Mở tệp `config.yaml` trực tiếp trên GitHub (bấm biểu tượng cây bút ✏️ để sửa):
- Thêm/bớt mã cổ phiếu Việt Nam trong mục `vn_stock.watchlist`.
- Thêm/bớt cặp coin Binance trong mục `crypto.watchlist`.
- Điều chỉnh độ nhạy RSI, Bollinger Bands, tỷ lệ khối lượng và thời gian chống spam (`cooldown`).

## 4. Lưu ý vận hành GitHub Actions
- **Độ trễ cron**: Lịch `schedule` của GitHub Actions có thể trễ nhẹ 3–10 phút vào giờ cao điểm hệ thống.
- **Quy định 60 ngày không hoạt động**: GitHub tự động tạm dừng workflow lịch định kỳ nếu repository không có bất kỳ commit nào trong 60 ngày liên tiếp. Mỗi 1–2 tháng bạn chỉ cần vào tab **Actions** kiểm tra hoặc chỉnh nhẹ `config.yaml` để gia hạn.
- **Chạy thử trên máy cá nhân (tùy chọn)**:
  ```bash
  pip install -r requirements.txt
  python main.py --dry-run --force-vn
  ```
