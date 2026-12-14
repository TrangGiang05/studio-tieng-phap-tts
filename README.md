# Studio Text to Speech Tiếng Pháp (A1 / A2 / B1 & DELF)

Web chuyển văn bản / hội thoại tiếng Pháp thành audio biểu cảm tự nhiên như người thật, tích hợp sẵn chế độ lặp 2 lần kèm tiếng bíp chuẩn DELF.

## Chạy thử trên máy cá nhân

1. Tạo file `.env` từ `.env.example` và điền `GEMINI_API_KEY`.
2. Cài thư viện và chạy server:
   ```bash
   pip install -r requirements.txt
   python -m uvicorn app:app --host 127.0.0.1 --port 8000
   ```
3. Mở trình duyệt tại `http://127.0.0.1:8000`.

---

## Đưa lên mạng miễn phí thành link web (Render — khuyên dùng)

1. **Đẩy code lên GitHub** (chọn **Private** hoặc Public đều được — file `.gitignore` đã tự chặn `.env` để không bao giờ lộ API key):
   ```bash
   git init
   git add .
   git commit -m "Studio Audio Tieng Phap"
   ```
   Tạo 1 repository mới trên https://github.com/new rồi đẩy code lên.
2. **Tạo Web Service miễn phí trên Render** (https://render.com):
   - Đăng nhập bằng GitHub → bấm **New +** → **Blueprint** (hoặc **Web Service**) → chọn repository vừa tạo.
   - Render sẽ tự đọc file `render.yaml` (`pip install -r requirements.txt` & `uvicorn app:app --host 0.0.0.0 --port $PORT`).
3. **Điền 2 biến môi trường (Environment Variables)** trên Render:
   - `GEMINI_API_KEY`: dán Gemini API key của bạn.
   - `APP_PASSCODE`: đặt một mã PIN riêng (vd. `2026` hoặc ngày kỷ niệm) để chỉ bạn và bạn gái mở được web, tránh người lạ dùng hết quota miễn phí.
4. Bấm **Deploy** → chờ khoảng 2 phút, Render sẽ cấp một đường link cố định dạng `https://studio-tieng-phap-tts.onrender.com` để gửi cho bạn gái mở dùng trên cả điện thoại lẫn máy tính!

*(Lưu ý: Gói miễn phí của Render sẽ tự ngủ sau 15 phút không ai mở; lần đầu mở lại chờ khoảng 20–30 giây là web tự thức dậy bình thường.)*

---

## Phương án thay thế: Hugging Face Spaces (miễn phí, dùng Docker)

1. Tạo Space mới tại https://huggingface.co/new-space → chọn SDK **Docker** (chọn Blank) → đặt chế độ Public hoặc Private.
2. Upload các file: `Dockerfile`, `requirements.txt`, `app.py`, `audio_engine.py`, và thư mục `static/`.
3. Vào **Settings → Variables and secrets** → thêm 2 secret `GEMINI_API_KEY` và `APP_PASSCODE`.
4. Space tự build và cấp link chạy ngay trên cổng `7860`.
