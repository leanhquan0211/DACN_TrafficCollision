# DACN Traffic Collision

Đồ án nghiên cứu phát hiện và cảnh báo va chạm xe–xe từ video CCTV cố định. Mục tiêu là hiểu liệu quỹ đạo và diễn biến chuyển động có giúp giảm báo sai, đồng thời đo chi phí của toàn hệ thống. Đã có đánh giá sự kiện E3/E4 với giới hạn nguồn, camera và runtime được công bố; chất lượng hiện tại chưa đủ để kết luận hệ thống hoạt động tốt hoặc giải quyết RQ1/RQ2.

## Luồng xử lý

```mermaid
flowchart LR
    A[Video CCTV] --> B[YOLO tìm phương tiện]
    B --> C[ByteTrack giữ ID tạm]
    C --> D[Cặp xe và đặc trưng chuyển động]
    D --> E[Luật B2 / MLP T0 / GRU B3]
    E --> F[FSM cảnh báo]
    F --> G[Ảnh, clip và metadata]
    H[B0: YOLO vùng accident] --> I[B1: lọc điểm theo thời gian]
    I --> J[Evaluator sự kiện dùng chung]
    F --> J
```

YOLO vehicle pretrained tìm xe; B0 là detector `accident` riêng. ByteTrack gán ID tạm trong một video. Bbox chồng nhau, điểm luật hoặc cảnh báo thử nghiệm chưa tự chứng minh va chạm. Không suy FPS nguồn CADP từ FPS trình chiếu.

## Baseline và trạng thái

**06/12/2026:** Người dùng đã mở lại E4a–E4d, B0 hard-negative retrain tách biệt và đánh giá cuối. Trạng thái thực thi, chốt chống rò rỉ và số đo mới được ghi duy nhất tại [WORKLOG.md](WORKLOG.md#thực-thi-e4-được-mở-lại-06122026--asiabangkok); mốc tạm dừng v036 là lịch sử. Các artifact đã khóa vẫn bất biến.

**Chỉ dẫn hiện hành 07–09/12/2026:** nghiên cứu và kiểm chứng trước khi mở hướng tiếp theo. Mọi tính toán nặng, gồm train/resume, decode, trích đặc trưng, inference và đánh giá hàng loạt, chỉ trên Kaggle miễn phí; không chạy trên laptop. Cohort C và test E4 đã mở được giữ làm đối chứng/chẩn đoán, không gọi lại là test mới nguyên vẹn. Mục tiêu tiếp tục là Strict event F1 trên 0,50 ở cả hai cohort; chỉ được công bố đạt sau đo thực tế với cấu hình chọn trên validation. Quyết định, kiểm tra Kaggle, nguồn nghiên cứu và điều kiện chuyển bước nằm trong [WORKLOG.md](WORKLOG.md); không tạo nhật ký Markdown khác.

Hướng nghiên cứu tiếp theo tách hai hợp đồng: pixel/decoder phải được kiểm trước khi so mô hình, và mốc impact của cảnh phải được phân biệt với nhãn danh tính cặp hoặc nhãn từng frame. Nhánh scene causal được ưu tiên kiểm có đối chứng để xử lý tình huống thiếu track; chưa chuyển nhãn điểm thành dense negatives hoặc nhận điểm số mục tiêu là kết quả. Căn cứ và điều kiện mở pilot nằm trong [WORKLOG.md](WORKLOG.md).

Decoder phải khai báo matrix/range và bảo toàn PTS. Chế độ tái lập màu của baseline lịch sử và chế độ diễn giải matrix metadata cho thí nghiệm mới được quản lý riêng; thay decoder không tự là cải tiến mô hình. [Hợp đồng pixel đã kiểm trên pilot development](outputs/system_evidence/v062_legacy_decoder_build_validation/decoder_contract.json) là căn cứ cho bước tích hợp, không thay snapshot hoặc số đo đã khóa.

| Baseline | Vai trò | Trạng thái ngắn |
| --- | --- | --- |
| B0 | Detector vùng accident từng ảnh | Có frozen baseline và cặp clean-control/hard-negative mới; đã chấm sự kiện. Không suy chất lượng onset từ metric ảnh/clip. |
| B1 | EMA hoặc k-of-N trên điểm B0 | Đã chấm parity và sự kiện không cap một cảnh báo nhân tạo. |
| B2 | Vehicle YOLO + ByteTrack + luật chuyển động | Có cache/demo và đánh giá; còn giới hạn coverage/FP. [Báo cáo B2 lịch sử](docs/B2_BASELINE_FINAL.md) |
| T0 | MLP trên đặc trưng cặp xe hiện tại/tổng hợp | Đã train E3/E4 và so sánh theo giao thức sự kiện; số đo và phạm vi trong worklog. |
| B3 / T1 | GRU một chiều trên cửa sổ quá khứ | Đã train GRU/time-aware E3/E4; kết quả cửa sổ và toàn hệ thống phải báo riêng. |

Mở **[WORKLOG.md](WORKLOG.md)** để xem trạng thái hiện tại, quyết định đã chốt và bước tiếp theo. [Nhật ký cũ](progress/README.md) là tài liệu lịch sử. Hồ sơ sự kiện, nhãn và dữ liệu phải phân biệt nguồn tác giả, dữ liệu chưa rõ nhãn, validation và test độc lập.

## Bắt đầu trên máy mới

Muốn xem cây gọn trong VS Code, mở [DACN_Explore.code-workspace](DACN_Explore.code-workspace); khi cần kiểm dataset/output lịch sử, mở [DACN_Full.code-workspace](DACN_Full.code-workspace). Output mới dùng [kiến trúc lưu artifact](docs/STORAGE_ARCHITECTURE.md) và [registry](data/registries/project_explorer.json); dashboard Explore có một tab **Tìm artifact** cho cả vị trí chuẩn và LEGACY.

1. Đọc [GETTING_STARTED](docs/GETTING_STARTED.md): môi trường, các file cần tải, nguồn và vị trí lưu.
2. Xem [catalog dữ liệu](data/download_catalog.json), rồi chạy `scripts/check_project_assets.py` theo hướng dẫn để kiểm file thật. Media, checkpoint và môi trường lớn không có sẵn sau khi clone Git.
3. Xem [scripts/README](scripts/README.md) để chọn lệnh; không cần chạy tất cả. Đọc [AGENTS.md](AGENTS.md) và [workbook định hướng](YOLO_Lo_trinh_DACN.xlsx) trước khi thay đổi hướng, dữ liệu, model hoặc đánh giá.

## Chạy dashboard local

Từ PowerShell tại thư mục project:

```powershell
py -3.12 -m venv .venv-dashboard
.\.venv-dashboard\Scripts\python.exe -m pip install -r requirements-dashboard.txt
Set-Location frontend
npm ci
npm run build
Set-Location ..
.\.venv-dashboard\Scripts\python.exe -X utf8 -B scripts/serve_dashboard.py
```

Mở **[Khám phá đồ án](http://127.0.0.1:8765/explore)** để xem baseline, nguồn dữ liệu, version, cấu trúc và thuật ngữ. Dashboard chỉ đọc file/API; không điều khiển train. Cách chạy, cập nhật kiểm kê dung lượng và giới hạn xem tại [frontend/README.md](frontend/README.md).

## Đọc code theo thứ tự nào?

1. `scripts/run_all.py` và `scripts/inspect_video.py`: thứ tự chạy và cách kiểm video.
2. `scripts/run_detection.py`, `scripts/run_tracking.py`, `src/video_pipeline.py`: frame → YOLO → ByteTrack → video kết quả. `persist=True` giữ tracker trong một video; khi đổi nguồn cần reset/tạo model mới.
3. `src/b0_diagnostics.py`, `src/event_evaluator.py`: score frame, bộ lọc causal và ghép cảnh báo với sự kiện.
4. `src/motion_features.py`, `src/alert_fsm.py`, `scripts/run_b2_system.py`: cặp xe, đặc trưng, FSM và evidence thử nghiệm.

[Bản README trước khi rút gọn](docs/README_TRUOC_KHAM_PHA.md) giữ giải thích và ví dụ chi tiết lịch sử. Nguồn tra cứu chính: [literature review](reference/LITERATURE_REVIEW.md), [glossary](reference/GLOSSARY.md), [báo cáo](docs/BAO_CAO_TIEN_DO_DACN.md), [mục lục tài liệu](docs/README.md) và [hướng dẫn Kaggle](docs/kaggle_training.md).

## Quy ước làm việc

- Phân biệt bbox, frame, clip và sự kiện; không biến vùng chưa gán nhãn thành negative hoặc lấy kết quả validation làm test độc lập.
- Bảo toàn raw data, nhãn, split, checkpoint, hash và provenance. Trước thay đổi quan trọng, đọc nguồn sơ cấp và workbook; ghi lựa chọn/giới hạn vào tài liệu phù hợp.
- Cập nhật tiến độ và quyết định trong [WORKLOG.md](WORKLOG.md) theo Asia/Bangkok. Thư mục `progress/` giữ nhật ký lịch sử.
- Bảng version `vNNN_short_description` tại [registry Khám phá](data/registries/project_explorer.json) giữ run ID và Kaggle Notebook Version riêng. Output mới theo [kiến trúc lưu trữ](docs/STORAGE_ARCHITECTURE.md); B2, evaluator, evidence và audit DETRAC đã chuyển có kiểm hash. B0/B1, Kaggle và dữ liệu nguồn còn ở chỗ cũ dưới trạng thái LEGACY.
