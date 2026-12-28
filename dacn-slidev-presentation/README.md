# Slidev Presentation — DACN Traffic Collision Detection

Bộ slide báo cáo tiến độ và kết quả nghiên cứu (15 slide, tiếng Việt, phạm vi `B0 → E3`).

## Cấu trúc 15 slide (`slides.md` + `slides/01..15`)

1. **Tổng quan đề tài (01–02):** Trang bìa; Bài toán cảnh báo va chạm nhân quả & Câu hỏi nghiên cứu (RQ1, RQ2).
2. **Kiến trúc và dữ liệu (03–04):** Kiến trúc hai nhánh song song & hai đường Fusion; Dữ liệu công khai, cách ly `v009` & bộ đánh giá 408 video.
3. **Phương pháp nghiên cứu (05–09):** B0 (YOLOv8s); B1 Lọc thời gian & B2 ByteTrack; T0 (MLP) & B3 (GRU / TimeAware); Mở rộng E0–E3 & Temporal Ablation; Giao thức đánh giá Strict `[+0,50 s]`.
4. **Thực nghiệm và kết quả (10–12):** Hiệu chuẩn Fusion trên Development (75 video); Suy giảm tổng quát hóa Dev → Cohort B → Cohort C; Kết quả Independent Cohort C (102 video, 9 cấu hình khóa + ghi chú Parity `v036`).
5. **Phân tích và hiệu năng (13–14):** Nguồn gốc False Positive trên Cohort C; Benchmark tốc độ & VRAM trên RTX 3050 Ti Laptop GPU.
6. **Kết luận (15):** Tổng kết nghiên cứu & Trả lời RQ1 / RQ2.

## Cách chạy trên Windows (tránh lỗi ký tự `ĐACN` trong đường dẫn Vite)

```powershell
subst S: "N:\OneDrive\UIT\HK1\ĐACN\DACN_TrafficCollision\dacn-slidev-presentation"
Push-Location S:\
npm run dev -- --port 3030
# Hoặc build static:
npm run build
Pop-Location
subst S: /d
```
