# Hướng dẫn chạy Batch 1 trên Kaggle GPU (`dacn_kaggle_bundle_v1.zip`)

## 1. Phạm vi & An toàn dữ liệu
- **Bảo toàn hoàn toàn `author-test` (959 clip) và cohort `v009` (31 clip):** `preflight_manifest.json` (`5` clip) và `positive_batch_001_manifest.json` (`100` clip, `100` `source_video_id` độc lập) chỉ lấy từ **301 clip `author-train`**.
- **Không upload lại 3.2 GB video:** Dùng trực tiếp dataset công khai `picekl/accident` trên Kaggle.
- **Đúng chuẩn B2 baseline:** Bundle chứa sẵn `yolov8n.pt` (SHA `f59b3d83...`) và `configs/b2_motion_v2.json` (`imgsz=640`, `bytetrack.yaml`).

## 2. Upload đúng 1 file lên Kaggle
1. Upload file duy nhất: `outputs/data_audits/v015_kaggle_manifests/dacn_kaggle_bundle_v1.zip` (~6 MB, gồm notebook, code, `yolov8n.pt`, config và manifests) lên **Kaggle Datasets** với tên/slug **`dacn-kaggle-bundle`**.

## 3. Chạy Notebook 12 bước trên Kaggle
1. Mở **Kaggle Notebooks → New Notebook → File → Import Notebook** và chọn `kaggle/b2_temporal_batch_extraction.ipynb` (cũng có sẵn trong ZIP).
2. **Add Input:**
   - Dataset công khai: `picekl/accident`
   - Dataset vừa tạo: `dacn-kaggle-bundle`
3. **Settings:** Accelerator = **GPU T4 x2** (hoặc **P100**), Internet = **ON** (để `pip install ultralytics==8.4.178 lap==0.5.13`).
4. **Run All:**
   - Cell 6–7 chạy **Preflight (5 video)** và kiểm tra resume/skip tự động; nếu lỗi sẽ dừng trước khi chạy batch 100 video.
   - Cell 8–12 chạy **100 video Batch 1** (ghi cache nguyên tử sau mỗi video), tạo `pseudo_labels.json` và đóng gói `/kaggle/working/batch_001_out.zip` + `preflight_out.zip`.
   - *Resume giữa các phiên:* Nếu hết quota giữa chừng, lưu output thành dataset `dacn-batch-checkpoint` và gắn vào input ở phiên sau; Cell 8 sẽ tự động bỏ qua các video đã xong.

## 4. Import kết quả về máy local
Tải `batch_001_out.zip` về máy rồi chạy một lệnh duy nhất (tạo release mới, không ghi đè `v012`/`v013`/`v016`):

```powershell
.\.venv\Scripts\python.exe -X utf8 -B scripts/import_kaggle_batch.py `
  --input path\to\batch_001_out.zip `
  --manifest outputs/data_audits/v015_kaggle_manifests/positive_batch_001_manifest.json `
  --version v017_kaggle_batch1_release
```
