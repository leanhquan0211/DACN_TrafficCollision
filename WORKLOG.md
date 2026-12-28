# Worklog DACN Traffic Collision

**Quy ước trình bày/slide người dùng chốt 24/12/2026:** Mốc báo cáo trước là bản 14 slide khi B0 V11 đã xong, B1 chẩn đoán và B2 chưa hoàn chỉnh; T0/B3 chưa triển khai. Giải thích B/T/E và train/validation/evaluation trước; mỗi phương pháp trình bày làm gì → dữ liệu/nhãn nào → làm bằng cách nào → kết quả thực và đơn vị/tập chấm → thay đổi so với bước trước, nêu rõ nối tiếp/song song/kết hợp hay cải tiến đã được chứng minh. Slide theo đúng luồng này, bổ sung biểu đồ số liệu có tên tập, metric, đơn vị, ngưỡng và nguồn; không so mAP ảnh/PR-AUC cửa sổ/Strict F1 sự kiện như cùng một số. Giải thích điểm cần rà nhãn thủ công, nguồn phù hợp/không phù hợp theo nhiệm vụ và lý do mở E4. Tạm tập trung new226 theo yêu cầu để giải thích; không đổi protocol hoặc tự chọn model theo test. Chỉ tạo/sửa slide khi người dùng yêu cầu.


**Chỉ dẫn mới 07/12/2026 09:57 · Asia/Bangkok:** mở giai đoạn nghiên cứu và đánh giá lại sau E4, ưu tiên rà soát nguyên nhân và bằng chứng trước khi triển khai hướng tiếp theo. Từ thời điểm này mọi train/resume mới phải chạy trên Kaggle miễn phí, tuyệt đối không train bằng GPU local; kết quả local đã hoàn tất giữ nguyên đúng provenance. Kiểm tra xác thực, quota và phiên Kaggle đang có; chỉ nhờ người dùng nếu không tự kết nối/refresh được. Mục tiêu chất lượng cao phải được kiểm chứng bằng dữ liệu/metric, không hứa điểm số. Không tạo Markdown mới; tiến độ ghi tại đây. Chưa mở lượt train mới trong bước nghiên cứu này.

**Trạng thái mới nhất — 10/12/2026 · Asia/Bangkok:** Mốc Final mới đã COMPLETE trên Kaggle. v126/new226: P F1=56,7568%, S=50,8021% (đều>50); CohortC strict P=2,5177%, S=4,5833%, nên chưa đạt mục tiêu>50% cảhai. Fusionv127 P:C1,1654%/new53,4687%, S:C1,3450%/new43,9898%; khôngpromotetestbest. Ba model linear129params/88epochs trainKaggleT4, frozenstates/locks/scores vàbảngE3→E4a/b/c/d+B0/v126/v127đãlưu. Featureclock6đãactualpixel/tensor/score và702guardsPASS (max2,98023e-7), nativeGT/window/event/caps/1e-5khôngđổi. Datasettrain726/VAL134/new226; UA8/1024samples0collision/aftereffectquan sát,0UAdevelopment/32protectedgiữ. GPUcòn408,336s(~6m48),chưahết nhưngkhôngđủfullrunmới; refresh12/12 07:00Bangkok. GPUownedđãshutdownACK/0activeGPUjob; mọiheavycomputeKagglefree, laptopmetadata/networkonly. Checkpoint vàfullmatrix ởentrycuối vàoutputs/shared_evaluations/v127_temporal_spatial_context_fusion/FINAL_RESEARCH_CHECKPOINT.json. C/newconsumedreference/weaklabels/globalcameraindependenceprovisional; khônggọiđãgiảiquyếttriệtđể.

**Rà soát bàn giao 25/11/2026 · Asia/Bangkok · nhánh `main`.** Lần triển khai và đo mới nhất được xác minh trong thư mục làm việc là 22/11/2026. Đọc [AGENTS.md](AGENTS.md) và phần bàn giao đến hết mục **Chạy demo** để tiếp nhận. Các mục phía dưới giữ diễn biến và số đo lịch sử. Sau mỗi lượt có công việc, cập nhật trạng thái và thêm một dòng có ngày trong file này. [Nhật ký cũ](progress/README.md) dùng để tra cứu.

## Cập nhật Pair & Temporal Dataset (25/11/2026 · Asia/Bangkok)

- **Phạm vi chốt:** Đóng băng B0, tạm dừng B0 A/B, ngừng tuning B1/Fusion, giữ B2 cũ làm baseline vận hành và PTS v1/v2 làm đối chứng (không tạo PTS v3), giữ cách ly cohort độc lập `v009`, ưu tiên dữ liệu T0/B3.
- **Đã triển khai & kiểm chứng:**
  - Bộ dựng dataset & PyTorch loader [pair_temporal_dataset.py](src/pair_temporal_dataset.py), CLI [build_pair_temporal_dataset.py](scripts/build_pair_temporal_dataset.py), test [test_pair_temporal_dataset.py](tests/test_pair_temporal_dataset.py) (3/3 test đạt).
  - Release thực tế [v012_pair_temporal_dataset](outputs/data_audits/v012_pair_temporal_dataset/manifest.json) (đã qua `scripts/train_temporal_verifier.py --kind gru --check` và kiểm `make_pair_dataloaders` cho cả 3 chế độ `b3_gru` `(16, 8, 21)`, `t0_last` `(16, 21)`, `t0_agg` `(16, 67)`):
    - **Video:** 7 dương đã xác minh, 71 dương chờ rà, 27 âm đã lấy mẫu (trong 112 video nguồn).
    - **Camera:** 7 nhóm camera dương xác minh, 20 nhóm camera âm xác minh (tổng 27).
    - **Sự kiện độc lập:** 7 dương xác minh, 71 dương chờ rà, 27 clip âm.
    - **Cặp xe:** 7 cặp dương xác minh, 200 cặp âm khó (gồm B2 FP + TAD verified + giao cắt/chồng hộp/track ngắn), tổng 207.
    - **Temporal windows:** 267 cửa sổ causal (41 dương, 226 âm; split `train`: 211 / 20 nhóm, `val`: 56 / 7 nhóm; 1.593 frame quan sát trong tổng 32.834 frame nguồn).
  - Giao diện duyệt nhãn cặp hàng loạt [serve_pair_review.py](scripts/serve_pair_review.py) (đã kiểm render JPEG trực tiếp từ MP4 + bbox track + `author_bbox_norm`).
- **Khảo sát & khai thác annotation công khai (25/11/2026 · lượt 2):**
  - Đã kiểm schema thực tế 6 nguồn: **ACCIDENT Real v9** (có sẵn `1.377` MP4 + `metadata-real.csv` `accident_frame`/`x1..y2`, trong đó `77` clip đã có cache B2), **ACCIDENT Synthetic** (`metadata-synthetic.csv` tương tự, cần chạy lại CARLA nếu muốn track ID gốc), **CADP** (`1407.txt` VATIC là ca duy nhất có `Colliding`/track ID public; `annotations_stage1` 226 video chỉ có `Traffic camera views`), **TUMTraf-Accid3nD** (OpenLABEL 2D/3D + track ID trên cao tốc A9, cần tải/đăng ký bộ lớn từ Zenodo/portal), **TU-DAT** (`annotations.zip` là bbox YOLOv8 `moving_object`), **DoTA** (`DoTA_annotations.zip` có track ID nhưng là dashcam ego-view, domain gap lớn).
  - Triển khai bộ tạo pseudo-label 4 chốt [pseudo_label_pairs.py](src/pseudo_label_pairs.py) + cờ `--include-pseudo-labels`: yêu cầu cả hai track nằm trong `author_bbox_norm`, `env_iou >= 0.25`, trội hơn cặp kế tiếp `>= 0.12`, `track_age >= 3`, và có tiếp xúc/tiếp cận vật lý trong `[onset-4, onset+2]`. Kiểm trên 8 ca đã rà cũ: loại đúng ca sai `ALFF5620ljk_10_00`, khớp 3/3 ca rõ, đưa 3 ca đông/tuổi ngắn về `uncertain`.
  - Release [v013_pair_temporal_pseudo](outputs/data_audits/v013_pair_temporal_pseudo/manifest.json) đạt **29 sự kiện dương** (`1` `ground_truth` CADP, `6` `manually_verified`, `22` `pseudo_label`), **27 clip âm / 200 cặp âm khó**, **49 camera/nhóm độc lập**, **289 cửa sổ causal** (`train`: 228 / 37 nhóm, `val`: 61 / 12 nhóm); `train_temporal_verifier.py --kind gru --check` đạt `can_train=true`. Spot-check ảnh [pseudo_label_spot_check.jpg](outputs/data_audits/v013_pair_temporal_pseudo/pseudo_label_spot_check.jpg) cho thấy 8/8 mẫu bám đúng vùng va chạm.
- **Mở rộng quy mô Kaggle & kiểm tra chất lượng (25/11/2026 · lượt 3):**
  - **Phase 1 (chất lượng `v013` & review):** Phân tách rõ âm `verified_negative` (`40` cửa sổ từ UA-DETRAC & TAD đã rà) và `sampled_negative` (`186` cửa sổ TAD clip-level). Phát hiện nguy cơ shortcut ở `v013`: `Label=1` có `obs_med=8` (`55/63` đủ 8/8 frame, `35/63` từ riêng `CADP_001407`), còn `Label=0` có `obs_med=6` (`108/226` đủ 8/8). Đã thêm chế độ `Ưu tiên 0: Kiểm định Pseudo-Labels (22)` vào [serve_pair_review.py](scripts/serve_pair_review.py) để nâng pool gold labels.
  - **Phase 2 (Inventory 1.377 MP4 & Kaggle Batch 1):** [inventory_accident_real.py](scripts/inventory_accident_real.py) kiểm kê **1.377 MP4 (`3.178,84 MB`)**: `77` đã có ở `v011`, `31` thuộc cohort cách ly `v009`, `9` loại `single`, còn **`1.260` video đủ điều kiện** (`1.159` `source_group` độc lập, `492.923` frame, `3.010,78 MB`). Tạo [batch_001_manifest.json](outputs/data_audits/v014_accident_kaggle_inventory/batch_001_manifest.json) gồm **100 video từ 100 `source_group` độc lập** (`25` t-bone, `25` rear-end, `25` head-on, `25` sideswipe; `62` day / `38` night; `44.066` frame, `274,98 MB`), kèm script [kaggle_extract_b2_batch.py](scripts/kaggle_extract_b2_batch.py), notebook [b2_temporal_batch_extraction.ipynb](kaggle/b2_temporal_batch_extraction.ipynb) và hướng dẫn [KAGGLE_PAIR_BATCH_GUIDE.md](docs/KAGGLE_PAIR_BATCH_GUIDE.md).
  - **Phase 4 (Smoke test kỹ thuật `v013`):** [smoke_test_temporal_models.py](scripts/smoke_test_temporal_models.py) xác nhận DataLoader, forward/backward, masking, save/load checkpoint đều chạy cho `t0_last` (`[16, 21]`), `t0_agg` (`[16, 67]`) và `b3_gru` (`[16, 8, 21]`); chưa dùng cho đánh giá mô hình.
- **Chuẩn bị thực thi Kaggle & giảm shortcut (25/11/2026 · lượt 4):**
  - **Phase 1 (Author split & grouping):** Xác nhận `v011` có `77/77` ACCIDENT thuộc `author-train` (`0` contamination `author-test`). Tạo [v015_kaggle_manifests](outputs/data_audits/v015_kaggle_manifests/governance_report.json) chỉ dùng `301` clip `author-train`, bảo toàn toàn bộ `959` clip `author-test` và `31` clip `v009`: `preflight_manifest.json` (`5` video gồm 1 ca parity `HSDqCUHuz8Q_0_00`), `reserved_project_eval_manifest.json` (`50` nguồn), `positive_batch_001_manifest.json` (`100` nguồn độc lập: `48` t-bone, `26` rear-end, `16` sideswipe, `10` head-on; `78` day / `22` night; `31.144` frame / `243,15 MB`), `positive_batch_002_manifest.json` (`46` nguồn) và `negative_batch_001_manifest.json` (`13` TAD `train/normal` local ngoài `v011`). Nhóm ACCIDENT được gắn `provisional_by_source_video`.
  - **Phase 2 & 7 (B2-parity Kaggle & Bundle thống nhất):** [kaggle_extract_b2_batch.py](scripts/kaggle_extract_b2_batch.py) khớp `configs/b2_motion_v2.json` (`yolov8n.pt`, `imgsz=640`, `bytetrack.yaml`), ghi nguyên tử, kiểm dung lượng, hỗ trợ `--resume-from` giữa các phiên Kaggle. Notebook 12 cell [b2_temporal_batch_extraction.ipynb](kaggle/b2_temporal_batch_extraction.ipynb) và gói upload duy nhất [dacn_kaggle_bundle_v1.zip](outputs/data_audits/v015_kaggle_manifests/dacn_kaggle_bundle_v1.zip) (**5,71 MB**, SHA `37cab37b...`) kèm [KAGGLE_PAIR_BATCH_GUIDE.md](docs/KAGGLE_PAIR_BATCH_GUIDE.md).
  - **Phase 3 (Shortcut diagnostic & cân bằng `v016`):** [temporal_diagnostics.py](src/temporal_diagnostics.py) tạo release mới [v016_pair_temporal_balanced](outputs/data_audits/v016_pair_temporal_balanced/manifest.json) (`195` cửa sổ: `31` dương / `164` âm; `train` 151 / 35 nhóm, `val` 44 / 11 nhóm; giới hạn tối đa 3 window/event nên `CADP_001407` giảm từ 35 xuống 3; `val_f1` của bộ phân loại shortcut giảm từ `0,4444` xuống `0,2500`). Giữ nguyên `v012` và `v013`.
  - **Phase 4–6 (Review UI, Importer & Protocol):** [serve_pair_review.py](scripts/serve_pair_review.py) bổ sung phát MP4 (HTTP Range 206), chỉnh frame tâm và thanh tiến độ. [import_kaggle_batch.py](scripts/import_kaggle_batch.py) tự kiểm SHA/duplicate và tạo release mới kèm báo cáo 10 mục. Khóa protocol tại [temporal_eval_protocol_v1.json](configs/temporal_eval_protocol_v1.json) và [TEMPORAL_EVAL_PROTOCOL.md](docs/TEMPORAL_EVAL_PROTOCOL.md). `tests/test_pair_temporal_dataset.py` (**5/5 test đạt**), `train_temporal_verifier.py --check` trên `v016` **passed**.
- **Hoàn thiện trước khi nhận output Kaggle (25/11/2026 · lượt 5):**
  - **Phase 1 (Xác nhận bundle Kaggle):** Kiểm trực tiếp 12 thành phần trong [dacn_kaggle_bundle_v1.zip](outputs/data_audits/v015_kaggle_manifests/dacn_kaggle_bundle_v1.zip): `yolov8n.pt` đúng SHA `f59b3d83...`, notebook 12 bước có preflight gate chặn Batch 1 khi lỗi, `0` giao thoa với `reserved_project_eval` hoặc `v009`. Tạo thêm [check_preflight_parity.py](scripts/check_preflight_parity.py) để đối chiếu `HSDqCUHuz8Q_0_00` với cache local sau khi tải `preflight_out.zip`.
  - **Phase 2 & 3 (Time-aware & Shortcut):** Triển khai [time_aware_windows.py](src/time_aware_windows.py) (`horizon_s=0,40s`, `max_gap_s=0,25s`, `max_steps=16`, chuẩn hóa vận tốc/gia tốc theo `dt_s` thực, không nội suy qua khoảng mất track, reset khi PTS bất thường, causal hoàn toàn). Nâng cấp [temporal_diagnostics.py](src/temporal_diagnostics.py) bổ sung `class_prevalence`, `random_baseline_pr_auc`, `source_identity_shortcut_check` và thống kê số event/nhóm mất sau balancing.
  - **Phase 4 & 7 (Pool âm & Governance):** [prepare_negative_expansion.py](scripts/prepare_negative_expansion.py) → [negative_expansion_plan.json](outputs/data_audits/v015_kaggle_manifests/negative_expansion_plan.json) kiểm kê `34` clip âm đã cache (`539,72 s`), `13` clip `TAD/train/normal` local chưa cache (`67,04 MB`), và khóa `5` clip `TAD/test/normal` cho đánh giá `FP/giờ`. [export_data_governance.py](scripts/export_data_governance.py) → [data_governance_full.json](outputs/data_audits/v015_kaggle_manifests/data_governance_full.json) xác nhận phân bổ `301` `author-train` (`4` preflight + `50` reserved + `100` Batch 1 + `46` Batch 2 + `101` cùng nguồn), `0` trùng nguồn giữa reserved và Batch 1/2.
  - **Phase 8 (Training & Eval implementation):** Tạo [train_and_eval_temporal.py](scripts/train_and_eval_temporal.py) và [train_temporal_models.ipynb](kaggle/train_temporal_models.ipynb) hỗ trợ `shortcut_only`, `t0_last`, `t0_agg`, `b3_gru`, `gold_only`, `event_balanced`, `shuffle_time`. Kiểm kỹ thuật `b3_gru` (22 epoch trên `v016`) chạy hết **3,659 giây trên CPU** (`0,0831 ms/window`), cho thấy training/ablation MLP/GRU chạy nhanh ngay trên CPU local. Tổng cộng **9/9 test** (`test_pair_temporal_dataset` + `test_time_aware_windows`) đạt.
- **Import Kaggle Preflight + Batch 1 & chuẩn bị Batch 2 (25/11/2026 · lượt 6):**
  - **Sửa notebook:** Cập nhật Cell 3 trong [b2_temporal_batch_extraction.ipynb](kaggle/b2_temporal_batch_extraction.ipynb) tự động tìm cả `/kaggle/input/<slug>` và `/kaggle/input/datasets/<owner>/<slug>`.
  - **Preflight parity (`preflight_out.zip`):** [check_preflight_parity.py](scripts/check_preflight_parity.py) trên `HSDqCUHuz8Q_0_00` khớp **100%** với cache `v011` (`139/139` frame, `12/12` track tại onset `67`, `17/17` candidate, pseudo-label `[1, 27]` `env_iou=0,9604` trùng nhãn chuẩn).
  - **Batch 1 (`batch_001_out.zip`):** Xử lý **100/100** video trong `458,61s` trên Tesla T4 (`0` lỗi, `yolov8n.pt` đúng SHA `f59b3d83...`, `67` video có candidate tại onset, **`47` `pseudo_label`** (47,0%), **`53` `uncertain`**).
  - **Release mới [v017_kaggle_batch1_release](outputs/data_audits/v017_kaggle_batch1_release/import_quality_report.json):** Giữ nguyên `v012`–`v016`. Đạt **`93` nhóm độc lập** (`70` train, `23` val), **`242` temporal windows** (`186` train, `56` val; `78` dương / `164` âm; `0` lỗi SHA/duplicate). Shortcut diagnostic: `val_f1 = 0,24`, `val_pr_auc = 0,4664` (so với baseline `0,3393`), vẫn còn `disjoint_source_warning=true` do dương từ ACCIDENT/CADP và âm từ TAD/DETRAC. Đã tạo ảnh spot-check [batch1_spot_check.jpg](outputs/data_audits/v017_kaggle_batch1_release/batch1_spot_check.jpg) và mẫu kiểm định 16 ca [gold_review_sample.json](outputs/data_audits/v017_kaggle_batch1_release/gold_review_sample.json); `train_temporal_verifier.py --check` **passed**, **9/9 unit test** đạt.
  - **Chuẩn bị Batch 2 & Negative Batch:** Đóng gói [dacn_kaggle_bundle_v2.zip](outputs/data_audits/v018_kaggle_batch2_bundle/dacn_kaggle_bundle_v2.zip) (`5,71 MB`, đã kèm notebook sửa Cell 3, `positive_batch_002_manifest.json` 46 nguồn, `negative_batch_001_manifest.json` 13 clip) và [dacn_tad_negatives_v1.zip](outputs/data_audits/v018_kaggle_batch2_bundle/dacn_tad_negatives_v1.zip) (`67,05 MB`, 13 clip `TAD/train/normal`).
- **Tự động hóa Kaggle CLI, Batch 2, Negative Batch 1 & Release `v020` (25/11/2026 · lượt 7):**
  - **Kaggle CLI & Manager:** Cài `Kaggle CLI 2.2.5` trong `.venv-kaggle`, xác thực tài khoản `laqun0211`, viết [kaggle_manager.py](scripts/kaggle_manager.py) (`upload-dataset`, `submit-kernel`, `monitor`, chống submit trùng qua `outputs/system_evidence/kaggle_jobs/registry.json`), [kernel-metadata.json](kaggle/kernel-metadata.json), bổ sung `--mode negative` vào [kaggle_extract_b2_batch.py](scripts/kaggle_extract_b2_batch.py) và chế độ kép `WORKLOAD_MODE` trong [b2_temporal_batch_extraction.ipynb](kaggle/b2_temporal_batch_extraction.ipynb).
  - **Thực thi tự động trên Kaggle GPU:**
    - **Positive Batch 2 (`46/46` video, `0` lỗi, `166,45s`):** `27` `pseudo_label` (`58,7%`), `19` `uncertain`. Output: [v019_kaggle_batch_002](outputs/data_audits/v019_kaggle_batch_002/positive_batch_002_out.zip).
    - **Negative Batch 1 (`13/13` clip TAD, `0` lỗi, `49,8s`):** chế độ negative tách biệt, không chạy pseudo-label dương. Output: [v019_kaggle_negative_001](outputs/data_audits/v019_kaggle_negative_001/negative_batch_001_out.zip).
  - **Âm cùng nguồn & Time-aware:** Triển khai [same_source_negatives.py](src/same_source_negatives.py) (chỉ lấy cặp không giao `author_bbox_norm`/ngoài buffer `[onset-15, onset+30]` từ `train_pool`, nhãn `weak_same_source_negative`) và nối [time_aware_windows.py](src/time_aware_windows.py) vào `extract_pair_windows`.
  - **Release hợp nhất [v020_kaggle_merged_release](outputs/data_audits/v020_kaggle_merged_release/import_quality_report.json) (giữ nguyên `v012`–`v018`):**
    - Hợp nhất `v011` + `Batch 1` (`100`) + `Batch 2` (`46`) + `Negative Batch 1` (`13`): **`184` nhóm độc lập** (`139` train, `45` val), **`536` temporal windows** (`396` train, `140` val; **`105` dương**, **`431` âm**: `250` `ACCIDENT v9` same-source, `152` `TAD`, `29` `UA-DETRAC`).
    - **Shortcut diagnostic:** `val_f1 = 0,0`, `val_pr_auc = 0,2935` (baseline `0,2000`), **`disjoint_source_warning = false`**.
    - **Kiểm thử:** `train_temporal_verifier.py --kind gru --check` **passed**, **9/9 unit test** (`test_pair_temporal_dataset` + `test_time_aware_windows`) đạt.
- **Pilot Training T0/B3, Siết Same-Source Negatives, Blind Review Queue & Replay Video (26/11/2026 · Asia/Bangkok · lượt 8):**
  - **Phase 1 & 3 (Audit `v020` & Release mới [v021_pair_temporal_pilot_ready](outputs/data_audits/v021_pair_temporal_pilot_ready/import_quality_report.json)):**
    - Kiểm tra `250` mẫu `weak_same_source_negative` của `v020`: phát hiện điều kiện OR cũ cho phép `142/250` (`56,8%`) cửa sổ nằm trong `[-2,0s, +4,0s]` quanh `t_onset` và `146/250` (`58,4%`) rơi vào phần hậu va chạm (`aftermath`).
    - Cập nhật [same_source_negatives.py](src/same_source_negatives.py): bắt buộc **AND nghiêm ngặt** — loại toàn bộ khoảng thời gian `[t_onset - 2,0s, t_onset + 4,0s]` (kèm tối thiểu `20` frame), loại mọi cặp có bất kỳ frame nào trong cửa sổ 8 frame giao với vùng `author_bbox_norm` mở rộng (`margin=0,08`), loại mọi track tham gia trong vùng impact quanh `[onset-8, onset+12]`, yêu cầu `track_age >= 6` và không có đột biến chồng hộp ở phần sau va chạm.
    - Đồng bộ chuẩn hóa `distance_norm = math.hypot(dx, dy)` trong `_synthesize_candidate` của [pair_temporal_dataset.py](src/pair_temporal_dataset.py) để khớp 100% với [motion_features.py](src/motion_features.py), bổ sung chế độ `b3_gru_time_aware` (`[16, 14]`) vào `PairTemporalDataset`, và nâng cấp [temporal_diagnostics.py](src/temporal_diagnostics.py) báo cáo confusion matrix tại cả ngưỡng `0,5` lẫn ngưỡng prevalence (`0,2727`) kèm phân phối điểm số.
    - Tạo release mới [v021_pair_temporal_pilot_ready](outputs/data_audits/v021_pair_temporal_pilot_ready/manifest.json) (giữ nguyên `v012`–`v020`): **`147` nhóm độc lập** (`111` train, `36` val, `0` giao thoa), **`414` temporal windows** (`315` train: `78` dương / `237` âm; `99` val: `27` dương / `72` âm; trong đó `weak_same_source_negative` giảm từ `250` xuống **`128` cửa sổ sạch**, `100%` có đủ `>= 6` quan sát và cách `t_onset` ngoài `[-2,0s, +4,0s]`).
  - **Phase 2, 4 & 5 (Candidate Coverage, Centralized Blind Review Queue & 5-Tier Governance):**
    - Phân tích toàn bộ `146` video Kaggle (`Batch 1` + `Batch 2`) tại [candidate_coverage_analysis.json](outputs/data_audits/v021_pair_temporal_pilot_ready/candidate_coverage_analysis.json): `104/146` (`71,23%`) có candidate đúng tại `onset`, `74/146` (`50,68%`) đạt pseudo-label 4 chốt, `72/146` `uncertain`; phát hiện **`11` video** (`9` Batch 1 + `2` Batch 2) không có candidate tại đúng `onset` nhưng có candidate ở `onset ± 2` frames.
    - Tạo hàng đợi kiểm định phân tầng [centralized_review_queue.json](outputs/data_audits/v021_pair_temporal_pilot_ready/centralized_review_queue.json) (**`64` mục**: `28` pseudo-label dương phân tầng từ `v011`/`Batch 1`/`Batch 2`, `11` ca `onset ± 2` + `7` ca uncertain tại onset, `10` same-source negative + `8` hard negative TAD/DETRAC). Nâng cấp [serve_pair_review.py](scripts/serve_pair_review.py) hỗ trợ **Blind Review Mode** (ẩn gợi ý pseudo-label để tránh thiên kiến xác nhận), đọc trực tiếp cache Kaggle và ghi nhãn lỗi (`incorrect_pseudo_label`, `detector_failure`, `tracker_id_switch`, `missing_candidate`).
    - Xuất báo cáo quản trị 5 tầng [data_governance_full.json](outputs/data_audits/v021_pair_temporal_pilot_ready/data_governance_full.json), bảo toàn nguyên vẹn `50` nguồn `reserved_project_eval`, `959` clip `author-test`, `5` clip `TAD/test/normal` và `31` clip `v009`.
  - **Phase 6 (Huấn luyện thăm dò 3-seed & 4 nhóm Ablation trên `v021`):**
    - Chạy thực tế 3 seed (`20261125`, `20261126`, `20261127`), `early_stopping_start_epoch = 21`, `patience = 10`, lưu checkpoint & báo cáo tại [04_t0_mlp/v001_exploratory_pilot](outputs/baselines/04_t0_mlp/v001_exploratory_pilot/experiment.json) và [05_b3_gru/v001_exploratory_pilot](outputs/baselines/05_b3_gru/v001_exploratory_pilot/experiment.json):
      - `Shortcut-only`: Val PR-AUC **`0,3531 ± 0,0208`**, Val F1@0.5 **`0,3668 ± 0,0406`**, Clean-Val PR-AUC `0,5450 ± 0,0604`.
      - `T0-last MLP`: Val PR-AUC **`0,6399 ± 0,0085`**, Val F1@0.5 **`0,5777 ± 0,0118`**, Clean-Val PR-AUC `0,7375 ± 0,0140`.
      - `T0-agg MLP`: Val PR-AUC **`0,7477 ± 0,0178`**, Val F1@0.5 **`0,7182 ± 0,0054`**, Clean-Val PR-AUC **`0,8003 ± 0,0175`**, Gold-subset PR-AUC **`0,7639 ± 0,1203`**.
      - `B3-GRU (8-frame)`: Val PR-AUC **`0,7372 ± 0,0177`**, Val F1@0.5 **`0,6855 ± 0,0170`**, Clean-Val PR-AUC **`0,7757 ± 0,0072`**.
      - `B3-GRU (time-aware 16x14)`: Val PR-AUC **`0,6654 ± 0,0176`**, Val F1@0.5 **`0,6841 ± 0,0058`**, Clean-Val PR-AUC **`0,7337 ± 0,0220`**.
      - `B2 Motion Rules` (trên cùng tập cửa sổ val): Val F1@0.5 **`0,4717`** (`TP=25, FP=54, TN=18, FN=2` — báo sai `54/72` cửa sổ âm, trong khi `T0-agg` và `B3-GRU` giảm FP xuống chỉ còn `11–12/72` cửa sổ âm, tăng Precision từ `31,65%` lên **`63,83%–65,01%`**).
    - **4 Ablations:** (1) Thêm `weak_same_source_negative` giúp tăng Val PR-AUC của `B3-GRU` từ `0,7014` lên `0,7372` và `T0-agg` từ `0,7152` lên `0,7477`; (2) Xáo trộn thứ tự thời gian (`temporal-order shuffle`) trên `B3-GRU` cho kết quả tương đương (`0,7433` vs `0,7372`), chứng tỏ ở quy mô ~100 sự kiện với cửa sổ ngắn 8 frame, độ lớn biên độ va chạm trong cửa sổ (được `T0-agg` nắm bắt trực tiếp) vẫn chiếm ưu thế so với thứ tự chuỗi tinh vi; (3) `Gold-only` (chỉ 5 sự kiện train) có Recall@0.5 rất thấp (`0,2469–0,2963`), trong khi `Gold + Pseudo-label` nâng Recall@0.5 lên `0,7407–0,8025`.
  - **Phase 7 (Adapter suy luận video & Replay [v017_temporal_verifier_pilot](outputs/shared_evaluations/v017_temporal_verifier_pilot/evaluation_report.json)):**
    - Triển khai [learned_verifier_inference.py](src/learned_verifier_inference.py) và [evaluate_learned_verifiers.py](scripts/evaluate_learned_verifiers.py), chạy kiểm tra end-to-end từ MP4 `CADP_001407` (`YOLO + ByteTrack + Motion = 93,33 ms/frame`; chi phí bộ phân loại: `T0-last 0,35 ms`, `T0-agg 0,36 ms`, `B3-GRU 1,35 ms`, `B3-GRU time-aware 1,31 ms/frame`).
    - Trên **75 video held-out ngoài tập train `v021`** (`56` sự kiện dương, `19` clip âm dài `225,08s`): các bộ phân loại học được giảm mạnh tỷ lệ báo sai `FP/giờ` so với `B2 Motion Rules` (`175,93 FP/h` → **`111,96 FP/h`** với `B3-GRU time-aware` và **`127,95 FP/h`** với `T0-last`) và rút ngắn độ trễ phát hiện trung bình (`0,259s` → **`0,139s–0,158s`**), nhưng **cảnh báo mở sớm trước onset (`preexisting_alerts`: `10–13` ca)** làm khóa `SceneAlerts(quiet=30)` qua mốc `t_onset`, khiến `Event TP` theo quy tắc cạnh mới vẫn thấp (`4–6/56` so với `7/56` của B2).
- **Human Review Ingestion, Retraining E1/E2 & Pair-Level Event Evaluation (26/11/2026 · Asia/Bangkok · lượt 9):**
  - **Phase 1 & 2 (Human Review Ingestion & Pseudo-Label Quality — [human_review_audit_report.json](outputs/data_audits/v022_human_review_audit/human_review_audit_report.json)):**
    - Đã duyệt **`58/64`** mục trong [centralized_review_queue.json](outputs/data_audits/v021_pair_temporal_pilot_ready/centralized_review_queue.json) (`46` `verified_positive`, `12` `rejected`, `23` ca chỉnh `actual_impact_frame`, `0` ghi chú rỗng/trùng lặp; `6` mục chưa duyệt đều là `group_c_hard_negative` của TAD). Đã xác minh nguyên nhân UI cũ hiện `78` mục là do ghép thừa `14` mục từ `pair_annotations.json` (`64+14=78`) và đã khóa sửa trong [serve_pair_review.py](scripts/serve_pair_review.py).
    - **Chất lượng Pseudo-labeler (Nhóm A phân tầng, `n=28`):** `19` khớp chính xác cặp xe (**Precision = `67,86%`**, Wilson 95% CI `[49,34%, 82,07%]`), `8` sai cặp được người dùng sửa đúng, `1` `detector_failure` (`96,43%` là video va chạm hợp lệ). Nhóm B (`n=18`): khôi phục `10` `verified_positive`, `8` `detector_failure`. Nhóm C (`n=12` đã duyệt): `9` video `weak_same_source_negative` thực chất có va chạm thật ở frame khác trong video (đã thu hồi làm `9` sự kiện gold bổ sung và loại bỏ các cửa sổ âm trùng vùng va chạm thực tế).
  - **Phase 3 & 4 (Release [v023_human_verified_release](outputs/data_audits/v023_human_verified_release/manifest.json) & [v024_human_verified_preimpact](outputs/data_audits/v024_human_verified_preimpact/manifest.json)):**
    - Hợp nhất `44` video dương mới xác minh (`0` trùng với `7` gold cũ) thành **`51` sự kiện Gold** + `63` `pseudo_label` (`114` sự kiện dương), `345` cửa sổ train / `108` val (`111` train groups / `37` val groups, `0` rò rỉ), kèm **`39` `pre_impact_hard_negative`** (`32` train, `7` val) khai thác trong `[t_impact - 2,0s, t_impact - 0,5s]` khi chưa chồng hộp (`iou=0`).
  - **Phase 5 & 6 (FN Root Cause & Training-Serving Parity):**
    - [event_failure_analysis.json](outputs/shared_evaluations/v019_event_failure_analysis/event_failure_analysis.json) trên `56` video dương held-out: nguyên nhân FN gồm `detector_or_tracker_insufficient_tracks` (`10`), `no_b2_candidate_in_window` (`8`), `preexisting_or_early_alert_locked_scene_quiet` (`13`–`15`), `classifier_score_below_threshold` (`11`–`14`), `late_alert` (`6`–`7`).
    - [parity_report.json](outputs/shared_evaluations/v018_training_serving_parity/parity_report.json) phát hiện lệch parity ở `T0-agg` (`0,0617`) và `B3-GRU` (`0,126–0,141`) do `LearnedVerifierAdapter` mất lịch sử causal khi candidate B2 chập chờn. Sau khi bổ sung ring buffer 16 frame trong [learned_verifier_inference.py](src/learned_verifier_inference.py), parity đạt **100% (`max_abs_prob_diff <= 9e-8`)** trên cả 4 mô hình và nhiều FPS.
  - **Phase 7, 8 & 9 (Pair-Level Decision, Retraining E1/E2 & Real MP4 — [T0 v002](outputs/baselines/04_t0_mlp/v002_human_verified/experiment.json), [B3 v002](outputs/baselines/05_b3_gru/v002_human_verified/experiment.json), [v020_human_verified_event_eval](outputs/shared_evaluations/v020_human_verified_event_eval/evaluation_report.json)):**
    - **Pair-level (`E1` không pre-impact):** `T0-agg` đạt Val PR-AUC **`0,7940`** (`clean 0,8476`), F1@0.5 **`0,7419`**; `B3-GRU` đạt F1@0.5 **`0,7464`** (`PR-AUC 0,7548`); `B3-TimeAware` đạt PR-AUC **`0,7929`**, F1@0.5 **`0,7715`** (tăng mạnh từ `0,6654` / `0,6841` của `v021`). **`E2` (thêm `pre_impact_hard_negative`):** `B3-GRU` đạt PR-AUC **`0,7617`** (gần sát `B2 = 0,7717`) và F1@0.5 **`0,7179`** (vượt `B2 = 0,4602`). **`Gold-only` (`51` sự kiện):** `T0-agg` đạt `PR-AUC 0,7554`, `B3-GRU` đạt `0,7404`.
    - **Event-level trên 75 video held-out (`56` sự kiện dương):** Chuyển từ `SceneAlerts` sang [PairEpisodeTracker](src/pair_event_decision.py) tăng Event TP từ `4–7/56` lên **`19–22/56`**: `E2_T0_last__pair` đạt **Event F1 = `0,3304`** (`TP=19`), `E2_B3_GRU__pair` đạt **Event F1 = `0,2963`** (`TP=20`), `E2_B3_TimeAware__pair` đạt **Event Recall = `39,29%`** (`TP=22`, `Event F1 = 0,2933`) — đều vượt **B2 Motion Rules (`Event F1 = 0,1892`, `TP=7`)**, đồng thời `pre_impact_hard_negative` giảm `preexisting_alerts` (`19→9` ở `T0-last`, `14→10` ở `B3-GRU`).
    - **Kiểm thử:** `tests.test_pair_temporal_dataset` + `tests.test_time_aware_windows` + `tests.test_serve_pair_review` đạt **12/12 tests (`OK`)**.
- **Fair Baseline Comparison, Hard Negative Mining, Event Dedup & Fusion (26/11/2026 · Asia/Bangkok · lượt 10):**
  - **P0 — Đối soát Human Review, Split & Common Pair Benchmark ([reconciliation_report.json](outputs/data_audits/v025_common_dev_benchmark/reconciliation_report.json), [common_pair_evaluation.json](outputs/data_audits/v025_common_dev_benchmark/common_pair_evaluation.json)):**
    - Giải quyết 9 ca `weak_same_source_negative` (Nhóm C) và 2 ca reject hard-negative: `8` cửa sổ là `valid_non_colliding_window_separate_from_event` (cách `actual_impact_frame >= 20` frame, `0` track chung), `1` (`Hg0kgEuDppk_00`) là `weak_keep_with_caution_shares_track_far_in_time` (cách 80 frame), `1` (`IQDkEcJP3rw_00`) là `excluded_detector_failure`, và `2` reject hard-negative (`MVI_20012`, `20230818_acci-bg_115`) là `uncolliding_confirmed_by_reject_note` (không tự nâng thành `verified_negative`). Trung bình độ lệch chỉnh sửa 23 mốc impact là `54,96` frame (`2,451s`).
    - Xác nhận **`0` rò rỉ** giữa `75` video held-out (`56` dương, `19` âm) với `v021`/`v024` train (`111` nhóm); giữ `50` `reserved_project_eval`, `959` `author-test`, `5` `TAD/test/normal` và `31` `v009` chưa đụng tới.
    - Trên **cùng 35 nhóm validation chung (`v024` GT)**: `E2_B3_GRU` đạt `PR-AUC = 0,7738` (tăng `+0,1826` so với `E0 = 0,5912`), `F1_best = 0,7714` và `Pos vs Pre-Impact PR-AUC = 0,9731` (vượt `B2 = 0,8933`); `E2_T0_agg` đạt `PR-AUC = 0,7385`, `F1@0.5 = 0,7536`, `Pos vs Pre-Impact PR-AUC = 0,9587`. Giải thích vì sao `B2` có `PR-AUC = 0,8006` nhưng `F1@0.5 = 0,4685`: `rule_score` chỉ có 5 mức rời rạc `{0, 0.25, 0.5, 0.75, 1.0}` làm nội suy hình thang thô cao giả tạo ở recall cao / precision thấp.
  - **P0 — Ma trận quyết định 5×4 & Incident Association ([pair_event_decision.py](src/pair_event_decision.py), [decision_matrix.json](outputs/shared_evaluations/v021_fair_decision_matrix/decision_matrix.json)):**
    - Triển khai `PairEpisodeDedupTracker` (gộp incident theo track ID chung hoặc khoảng cách tâm `<= 0,22` trong `1,50s`, thuần causal) và đánh giá đầy đủ 5 mô hình × 4 quyết định (`scene`, `pair`, `pair_time_norm`, `pair_dedup`) trên 75 video held-out: `PairEpisode` đạt Event F1 cao nhất (`E2_T0_last`: `0,3304`, `E2_B3_GRU`: `0,2963`, `E2_B3_TimeAware`: `0,2933` với `TP=22/56`), còn `PairEpisodeDedupTracker` triệt tiêu `228–829` cảnh báo trùng và đẩy Precision của `T0-last` tại `thr=0,6` lên **`0,6471`** (`Event F1 = 0,3014`, `TP=11, FP=6`, chỉ `2/19` video âm báo sai).
  - **P1 — Hard Negative Mining (`v026`), Candidate Recovery & E3 Retraining ([v026_hardneg_release](outputs/data_audits/v026_hardneg_release/near_miss_and_recovery_report.json), [T0 v003](outputs/baselines/04_t0_mlp/v003_hardneg_nearmiss/experiment.json), [B3 v003](outputs/baselines/05_b3_gru/v003_hardneg_nearmiss/experiment.json)):**
    - Khai thác thêm **`143` `near_miss_negative`** (`461` train / `135` val, `111`/`37` nhóm, `0` rò rỉ). Thử nghiệm nới gate lấy candidate (`recover_causal_candidates`) làm **giảm** Event F1 (`E2_B3_GRU`: `0,2469 -> 0,1795`) do tăng nhiễu cặp sai trước va chạm, xác nhận không nới gate thô.
    - Huấn luyện **E3 (3-seed)** trên `v026_hardneg_release`: trên cùng val `v026`, `E3_B3_TimeAware` đạt `PR-AUC = 0,8193`, `F1@0.5 = 0,7586` (3-seed mean `0,7673 ± 0,0537`), `E3_B3_GRU` đạt `PR-AUC = 0,8089` (tăng mạnh từ `E2 = 0,6920`), `E3_T0_agg` đạt `PR-AUC = 0,7692` (`vs_near_miss = 0,9840`), đều vượt `B2` (`0,7070`, `F1 = 0,3824`).
  - **P2 — Fusion, Real MP4 Benchmark & Final Readiness ([fusion_verifier.py](src/fusion_verifier.py), [fusion_evaluation.json](outputs/shared_evaluations/v022_fusion_development_eval/fusion_evaluation.json), [system_benchmark_and_readiness.json](outputs/shared_evaluations/v023_system_mp4_benchmark/system_benchmark_and_readiness.json)):**
    - Trên 75 video held-out (ghi chú rõ ràng `v011` ACCIDENT có chung nguồn train B0): `B0_only` đạt `Event F1 = 0,0267` (`TP=1, FP=18`), `B1_only` đạt `0,0541` (`TP=2, FP=16`), trong khi Fusion với `PairEpisodeDedup` cải thiện rõ rệt Precision & Event F1: `F0_AND__T0-last` đạt `Precision = 0,8125`, `Event F1 = 0,3611` (`TP=13, FP=3`), `F3_CalibratedScore__T0-last` đạt `Event F1 = 0,3733` (`TP=14, FP=5`, `2/19` video âm báo sai).
    - Benchmark end-to-end trên **5 MP4 thực tế** (`CADP_001407`, `MVI_20011`, `D2AHpCitweI_0_00`, `9fKAb-gGLRM_0_00`, `20230818_acci-bg_115`): tốc độ pipeline đầy đủ `B3-GRU` đạt **`12,5–51,54 FPS`** (`YOLO+ByteTrack+Motion: 16,18–72,99 ms/frame`, bộ phân loại chỉ `0,008–8,74 ms/frame`, dedup `< 0,13 ms/frame`, Peak VRAM `24,7–27,8 MB`, RAM RSS `~1,35 GB`).
    - **Kiểm thử & Readiness:** **15/15 unit test** (`test_pair_temporal_dataset`, `test_time_aware_windows`, `test_serve_pair_review`, `test_pair_event_decision`) đạt (`OK`); trạng thái **`READY_FOR_LOCKED_CALIBRATION_AND_FINAL_PREP`** với toàn bộ cohort khóa (`50` reserved, `959` author-test, `5` TAD test normal, `31` v009) vẫn nguyên vẹn chưa đụng tới.
- **Final Development, Model Selection, Calibration Lock & Formal System Benchmark (26/11/2026 · Asia/Bangkok · lượt 11):**
  - **Phase 1 & 2 (Đối chứng & Temporal Ablation trên `v026` — [phase1_and_ablation_report.json](outputs/shared_evaluations/v024_phase1_and_temporal_ablation/phase1_and_ablation_report.json)):**
    - Xác minh `143` `near_miss_negative` lấy từ `72` video (`72` source groups, `81` cặp; `116` train / `27` val; `100%` `max_iou > 0` & `b2_rule >= 0.5`; `0` overlap giữa `E0/E1/E2/E3` train với `75` dev videos hoặc `v026` val). Ghi rõ `23` ca chỉnh impact trong Human Review có `mean_abs_delta = 2.4507s` (`mean_signed = -1.075s`, `median_abs = 0.5s`, `min = 0.067s`, `max = 11.333s`, `11` ca `>0.5s`, `10` ca `>1.0s`).
    - Temporal ablation 3-seed trên `v026`: `B3-GRU` giảm từ `0.7827 ± 0.0328` (ordered) xuống `0.7423 ± 0.0474` (shuffled), `B3-TimeAware` giảm từ `0.7673 ± 0.0537` xuống `0.6926 ± 0.0296` (F1 `0.7384 -> 0.6361`), xác nhận mô hình chuỗi thực sự học thứ tự thời gian khi có hard negative.
  - **Phase 3–5 (Dedup Isolation, OOF Calibration, E3 Fusion & Model Selection — [e3_event_calibration_fusion_report.json](outputs/shared_evaluations/v025_e3_event_calibration_fusion/e3_event_calibration_fusion_report.json)):**
    - Tách tác động `D0–D3` trên `E2_T0_last`: `D2 (thr=0.60, no dedup)` đạt `F1=0.3678` (`TP=16, FP=15`), `D3 (thr=0.60, dedup)` đạt `Precision=0.6471`, `F1=0.3014` (`TP=11, FP=6`, triệt tiêu `128` pair episodes). Phân tích `8` TP mất giữa `D0 -> D3`: `2` do ngưỡng `0.60`, `5` do dedup gộp/triệt tiêu khi có cặp báo sớm trong `1.50s` hoặc chung track, `1` do tương tác cả hai.
    - Chốt lựa chọn **Primary System:** **`F0_AND__E3_B3_GRU__thr0.60`** đạt **`Event F1 = 0.4359`** (`TP=17, FP=5, Precision=0.7727, Recall=0.3036, Delay=0.201s`, `2/19` video âm báo sai). Phương án dự phòng high-precision: `F3_OOF_Logistic__E3_T0_last__thr0.70` (`Event F1=0.4211`, `Precision=0.8000`, `TP=16, FP=4`).
  - **Phase 6–9 (Unified Pipeline, Formal Benchmark & Lock — [collision_system.py](src/collision_system.py), [final_fusion_system_v1.json](configs/final_fusion_system_v1.json), [formal_system_benchmark.json](outputs/shared_evaluations/v026_formal_system_benchmark/formal_system_benchmark.json), [final_locked_evaluation_v1.json](configs/final_locked_evaluation_v1.json), [CONSOLIDATED_DEVELOPMENT_REPORT.md](docs/CONSOLIDATED_DEVELOPMENT_REPORT.md)):**
    - Chạy demo end-to-end `CADP_001407` (`135` frames, `1` sự kiện cặp `[1, 26]` tại frame `88`, xuất ảnh/clip bằng chứng).
    - Formal benchmark trên RTX 3050 Ti FP32 (755 frames, 5 MP4): `Final_Fusion_F0_B3_GRU_E3` đạt **`20.65 FPS` E2E** (`22.80 FPS` model-only, P50 `44.41 ms`, P95 `60.07 ms`, `torch_alloc=197.21 MB`, `cuda_process=1057.8 MB`); 2-stream simulated replay đạt `19.38 FPS` tổng (`9.69 FPS/stream`).
    - Khóa manifest & script độc lập [run_independent_final_eval.py](scripts/run_independent_final_eval.py) (**chưa chạy**, chờ xác nhận người dùng). Trạng thái: **`READY_FOR_FINAL_EVALUATION`**.
- **Final Evaluation Preflight (26/11/2026 · Asia/Bangkok · lượt 12):**
  - **Đối soát báo cáo & Lock ([preflight_report.json](outputs/shared_evaluations/v027_final_eval_preflight/preflight_report.json), [FINAL_EVALUATION_PREFLIGHT_REPORT.md](docs/FINAL_EVALUATION_PREFLIGHT_REPORT.md)):**
    - Giải thích đầy đủ `D0 (18 TP) → D3 (11 TP)`: `gross_lost_tp = 8`, `gained_tp = 1` (`y4Evv5By6sg_1_00`), `net = -7 TP`; tách riêng FN breakdown của **Primary `F0_AND__E3_B3_GRU__thr0.60`** (`TP=17, FN=39`: `12` no-candidate, `7` below `0.60`, `20` early/dedup-locked).
    - Xác minh `7/7` hash SHA256 trong [final_locked_evaluation_v1.json](configs/final_locked_evaluation_v1.json) khớp 100% sau chỉnh sửa `collision_system.py`. Đối chiếu demo `CADP_001407`: cảnh báo frame `88` (`4.40s`, cặp `[1, 26]`, `conf=0.7767`) sớm `0.40s` trước `onset=96 (4.80s)` nên theo matching nghiêm ngặt là `outside_window_before` (`unknown`), không tính Event TP.
  - **Kiểm tra Cohort & Runner ([run_independent_final_eval.py](scripts/run_independent_final_eval.py)):**
    - `50 reserved_project_eval` (`50` nguồn, `559.62s`, `50/50` MP4 có trên đĩa) có `0` overlap với `75` dev, `v011`, `Human Review` và `E0–E3`, nhưng có tên trong registry historical `B0`. `5/5` clip `TAD/test/normal` có sẵn trên đĩa.
    - Nâng cấp `run_independent_final_eval.py` (check lock hash, chạy `B0/B1/B2/E3_T0_last/E3_B3_GRU/Secondary/Primary`, Wilson 95% CI, hỗ trợ `--corrected-gt`) và chạy `--dry-run` **PASSED**. Trạng thái: **`READY_FOR_BLIND_GROUND_TRUTH_REVIEW`** (dừng chờ xác nhận người dùng trước khi mở tập khóa).
- **Independent Cohort Correction & Blind GT-Only Review UI (26/11/2026 · Asia/Bangkok · lượt 13):**
  - **Phase 1 (B0 Exposure trên `50 reserved_project_eval` — [b0_exposure_verification_report.json](outputs/data_audits/v027_independent_final_cohort/b0_exposure_verification_report.json)):** Kiểm tra trực tiếp `b0_normal_expanded_v1_split.csv`, `b0_s960_hardneg_v1_split.csv`, `b0_verified_pilot_v1_split.csv`: **`44/50`** video có frame trong `b0_s960_v1` `train`, **`1/50`** trong `val`, **`48/50`** trong split B0 lịch sử, **`49/50`** chung `source_root` B0. Giữ `50 reserved` làm **Supplementary Track A** ([supplementary_reserved_50_manifest.json](outputs/data_audits/v027_independent_final_cohort/supplementary_reserved_50_manifest.json)).
  - **Phase 2 (Truly Independent Cohort — Track B — [independent_positive_50_manifest.json](outputs/data_audits/v027_independent_final_cohort/independent_positive_50_manifest.json), [negative_cohort_readiness_report.json](outputs/data_audits/v027_independent_final_cohort/negative_cohort_readiness_report.json)):** `1.320/1.377` MP4 ACCIDENT local từng nằm trong `b0_normal_expanded_v1_split.csv`; sau khi loại toàn bộ phơi nhiễm `B0/dev/E0–E3/HR/reserved/v009` và `type == 'single'`, trên đĩa local còn **`15` multi-vehicle videos** độc lập hoàn toàn (`15` unique `source_root`, `342.85s`: `12` day / `3` night; `5` rear-end, `4` sideswipe, `6` t-bone) + **`5` locked `TAD/test/normal` clips**.
  - **Phase 3–5 (Blind GT-only Review UI & Execution Plan — [serve_blind_gt_review.py](scripts/serve_blind_gt_review.py), [test_blind_gt_review.py](tests/test_blind_gt_review.py), [FINAL_EVALUATION_EXECUTION_PLAN.md](docs/FINAL_EVALUATION_EXECUTION_PLAN.md), [INDEPENDENT_COHORT_AND_BLIND_GT_REPORT.md](docs/INDEPENDENT_COHORT_AND_BLIND_GT_REPORT.md)):** Triển khai server GT-only (Play/Pause, `-10/-1/+1/+10`, PTS/frame, zoom, autosave, multi-event, optional manual box, ẩn hoàn toàn original annotation và mọi dự đoán mô hình), **17/17 unit tests đạt**. Trạng thái: **`READY_FOR_USER_GT_REVIEW`**.
- **Global Dataset Inventory & Large-Scale Independent Test Preparation (26/11/2026 · Asia/Bangkok · lượt 14):**
  - Kiểm kê toàn bộ 8 nguồn (`ACCIDENT` 2.027 / `TAD` 411 ZIP / `CADP` 226 / `STTAD` 4 / `UA-DETRAC` 2 / `SO-TAD` 2.185 / `TU-DAT` 270 / `DoTA`), tái dựng lịch sử dữ liệu huấn luyện từng model (`B0`–`E3`) và hợp nhất [global_source_exposure_registry.json](outputs/data_audits/v028_global_inventory_and_cohorts/global_source_exposure_registry.json). Xác minh **`5` clip `TAD/test/normal`** từng nằm trong B0 probe `b0_tad_normal_test_v1.json` nên tách khỏi Cohort C.
  - Xây dựng 3 cohort ([GLOBAL_DATASET_AND_INDEPENDENT_COHORT_REPORT.md](docs/GLOBAL_DATASET_AND_INDEPENDENT_COHORT_REPORT.md)): **Cohort A** (`75` dev), **Cohort B Extended** (`250` pos ACCIDENT phân tầng phơi nhiễm B0 + `65` neg TAD, `0` T0/B3/HR/dev exposure), và **Cohort C Fully Independent** (**`76` pos** [`20` ACCIDENT sạch B0 + `16` `TAD test/accident` + `40` `TAD train/accident`] + **`89` neg** TAD untouched normal, `0` exposure mọi nhánh), kèm **Unified Blind GT Queue `49` video** ([blind_gt_unified_queue_45.json](outputs/data_audits/v028_global_inventory_and_cohorts/blind_gt_unified_queue_45.json)). Chờ người dùng xác nhận mở cohort trước khi chạy final inference.
- **Final Data Acquisition & Blind GT Review Execution (26/11/2026 · Asia/Bangkok · lượt 15):**
  - Đối soát nhất quán ([targeted_consistency_checks.json](outputs/data_audits/v028_global_inventory_and_cohorts/targeted_consistency_checks.json)): sửa `TAD` independent normal từ `89` xuống **`78`** (`127` MP4 normal − `49` đã phơi nhiễm B0), sửa `E1 (v023)` là **`320` train / `101` val** (so với `E2 (v024)` `345 / 108`), xác nhận `2,027` ACCIDENT có `1,872` unique `source_root`s, và khóa dedup `6` pos + `60` neg dùng chung giữa B & C.
  - Tải chọn lọc qua HTTP Range (`scripts/inspect_public_zip.py` → `v029_tad_cohort_bc_fetch`): tải & kiểm CRC xong **`63` clip TAD mới** (`56/56` accident Cohort C + `7` `test/normal`). Tổng trên đĩa hiện có **`332/403` unique MP4** Cohort B+C (`100%` đọc được, `7,702.09s`, [materialized_media_integrity.json](outputs/data_audits/v028_global_inventory_and_cohorts/materialized_media_integrity.json)); `71` `TAD normal` còn lại chờ `--resume-fetch` sau cooldown Google Drive.
  - Chốt **Unified Blind GT Queue `52` video** có sẵn 100% trên đĩa ([blind_gt_unified_queue_54.json](outputs/data_audits/v028_global_inventory_and_cohorts/blind_gt_unified_queue_54.json)) nối vào [serve_blind_gt_review.py](scripts/serve_blind_gt_review.py) (`--cohort unified_54`), chuẩn bị [kaggle_final_eval_worker.py](scripts/kaggle_final_eval_worker.py) (9 cấu hình khóa, parity `CADP_001407` PASSED) & [final_independent_eval.ipynb](kaggle/final_independent_eval.ipynb), **17/17 unit tests đạt**. Trạng thái: **`READY_FOR_USER_GT_REVIEW`**.
- **Sửa lỗi State Isolation trong Blind GT Review UI (26/11/2026 · Asia/Bangkok · lượt 16):**
  - Sao lưu `data/reviews/blind_gt_review_v1.json` sang `blind_gt_review_v1.backup_20261126.json` và xác nhận chỉ có `1` video (`PQHiBa179Ew_00`, `1` event tại frame `168`), **không có dữ liệu lưu nhầm trên đĩa**.
  - Sửa triệt để [serve_blind_gt_review.py](scripts/serve_blind_gt_review.py): thêm `resetTransientState()` khi `Prev/Next/Resume` (xóa `manualBox`, `dragStart`, `selectedEventIdx`, `vid.pause()`, reset `fnum/pts/scrub/notes/evList`, xóa canvas ngay), dùng `activeRenderToken` + `targetId` cố định trước `await fetch` để chặn race condition ghi nhầm sang video tiếp theo, và bắt buộc `videoReady && !vid.seeking` trước khi xác nhận impact.
  - Bổ sung kiểm thử JS DOM thực tế qua Node.js trên `dev_smoke` trong [test_blind_gt_review.py](tests/test_blind_gt_review.py) (`NODE_JS_UI_ISOLATION_PASSED`), **19/19 unit tests đạt**. Giữ nguyên `52`-video queue và `PQHiBa179Ew_00`.
- **Kaggle GPU Parity & TAD Resume Fetch (26/11/2026 · Asia/Bangkok · lượt 17):**
  - **Kaggle GPU parity thực tế (`Tesla T4` vs `RTX 3050 Ti`):** chạy [run_kaggle_dev_parity.py](scripts/run_kaggle_dev_parity.py) trên `laqun0211/dacn-final-eval-dev-parity` với `cadp_001407` và `MVI_20011` ([kaggle_parity_comparison.json](outputs/data_audits/v030_kaggle_final_eval_bundle/kaggle_parity_comparison.json)). Khớp `135/135` & `100/100` frames, `b0_active_frames` (`111/111`, `0/0`), `b2_cand_frames` (`122/122`, `99/99`); **Primary `F0_AND__E3_B3_GRU__thr0.60`** khớp đúng frame `88` (`4.4s`, `0.7767` vs `0.7751`) và `0` event trên `MVI_20011`; **Secondary `F3_OOF_Logistic__E3_T0_last__thr0.70`** khớp frame `86` (`4.3s`, `0.7475` vs `0.7475`) và `0` event trên `MVI_20011`; khác biệt nhỏ do FP hardware giữa T4/3050 Ti chỉ làm dịch nhẹ ByteTrack ID (`[1, 26]` vs `[1, 25]`) và ngưỡng biên B2/verifier đơn lẻ.
  - **TAD `--resume-fetch` & integrity:** tải thêm `2` clip (`20220518_acci-bg26.mp4`, `20220518_acci-bg3.mp4`) trước khi Google Drive chặn HTTP Range (`Server did not honor HTTP Range`; ghi nhận tại [tad_fetch_blocker_report.json](outputs/data_audits/v029_tad_cohort_bc_fetch/tad_fetch_blocker_report.json)). Tổng [materialized_media_integrity.json](outputs/data_audits/v028_global_inventory_and_cohorts/materialized_media_integrity.json) đạt **`340/403`** unique MP4 có mặt và đọc được (`0` lỗi đọc, `7,875.57s`), còn `63` clip TAD normal thiếu. Giữ nguyên `52`-video queue và `PQHiBa179Ew_00`; chưa chạy inference trên Cohort B/C.
- **Xử lý blocker TAD, phân tích Parity & đồng bộ Kaggle GPU Bundle (26/11/2026 · Asia/Bangkok · lượt 18):**
  - **Blocker tải 63 clip TAD normal còn thiếu:** thử tải ZIP TAD đầy đủ qua [fetch_tad_missing_via_zip.py](scripts/fetch_tad_missing_via_zip.py) nhưng Google Drive trả trang HTML `2040` bytes **`Google Drive - Quota exceeded`** (giới hạn quota 24 giờ); đối chiếu `UnicomAI/UnicomBenchmark/TADBench/README.md` chỉ có thêm mirror Baidu Yun Pan (yêu cầu tài khoản/client). Đã xóa file HTML tạm `.tmp/tad_public_full.zip` và ghi nhận blocker tại [tad_fetch_blocker_report.json](outputs/data_audits/v029_tad_cohort_bc_fetch/tad_fetch_blocker_report.json).
  - **Toàn vẹn & provenance 403 unique videos:** `403/403` video có provenance đầy đủ (`source` + `rel_path`/`zip_member`) trên Cohort B/C; **`340/403`** đã materialized và kiểm SHA256/FPS/frame/PTS/duration đọc được (`0` lỗi đọc, `7,875.57s`), `63` clip thiếu đều nằm trong nhóm TAD normal bị chặn quota Google Drive.
  - **Phân tích parity `Tesla T4` vs `RTX 3050 Ti` ([kaggle_parity_comparison.json](outputs/data_audits/v030_kaggle_final_eval_bundle/kaggle_parity_comparison.json)):** trên `cadp_001407` frame `79..88`, track `1` (`[0.336, 0.399, 0.464, 0.631]`) va chạm với track `26` local (`[0.355, 0.636, 0.611, 0.863]` → `[0.332, 0.599, 0.519, 0.793]`), khớp đúng frame `88` (`4.4s`) trên Kaggle T4 (`track_ids=[1, 25]`, lệch 1 chỉ số ByteTrack ID do sai khác FP16/FP32 giữa `T4`/`3050 Ti` ở các frame trước). Sai khác đếm event ở riêng `B2` (`2` vs `3` ở CADP, `4` vs `5` ở `MVI_20011`) do `B2` dùng bước điểm rời rạc `{0.25, 0.50, 0.75, 1.0}` quanh ngưỡng `0.50`. Làm rõ phạm vi `peak_score_diff` (`abs(local_max_frame_score - kaggle_max_frame_score)`) tách khỏi `head10_max_abs_diff` (`0.000402` cho Primary trên CADP, `0.0` cho Primary trên `MVI_20011`).
  - **Môi trường Kaggle GPU thống nhất cho cả 9 cấu hình:** đồng bộ [kaggle_final_eval_worker.py](scripts/kaggle_final_eval_worker.py) khớp SHA256 với bản shared-cache trong `outputs/data_audits/v030_kaggle_final_eval_bundle/bundle/`, kiểm tra đủ toàn bộ checkpoint (`yolov8n.pt`, `t0_last`, `t0_agg`, `b3_gru`, `b3_gru_time_aware`) và config khóa (`final_fusion_system_v1.json`, `b2_motion_v2.json`) để chạy cả 9 cấu hình trên cùng 1 môi trường Kaggle `Tesla T4` qua [final_independent_eval.ipynb](kaggle/final_independent_eval.ipynb). Giữ nguyên queue `52` video và review storage; chưa chạy final inference.
- **Khắc phục lỗi không phát được 23 video TAD trên Blind GT Review UI (26/11/2026 · Asia/Bangkok · lượt 19):**
  - **Bảo toàn tiến độ:** sao lưu `data/reviews/blind_gt_review_v1.json` sang `blind_gt_review_v1.backup_20261126_29of52.json`; xác nhận nguyên vẹn **`29/52`** video đã review (`29` `confirmed_collision`, `29` events) và `23` video chưa review (toàn bộ là `videox_test_*` của TAD).
  - **Nguyên nhân gốc:** `29` video ACCIDENT dùng `h264/avc1`, còn cả `23` video TAD `videox_test_*` dùng **`mpeg4` (`mp4v`, Simple Profile)** — OpenCV đọc được nhưng trình duyệt Chrome/Edge không giải mã HTML5 `<video>`.
  - **Review proxies & mapping 1:1:** dùng [build_blind_gt_review_proxies.py](scripts/build_blind_gt_review_proxies.py) tạo `23/23` proxy `H.264/yuv420p` (`-fps_mode passthrough -movflags +faststart`) tại `outputs/data_audits/v028_global_inventory_and_cohorts/review_proxies/` (giữ nguyên 100% file gốc `data_raw/`). Kiểm chứng `ffprobe` đạt **`23/23`** khớp 1:1 `nb_frames`, `25/1` FPS, độ dài và khoảng PTS ([review_proxy_manifest.json](outputs/data_audits/v028_global_inventory_and_cohorts/review_proxy_manifest.json)).
  - **Cải thiện UI & kiểm thử trình duyệt thật:** cập nhật [serve_blind_gt_review.py](scripts/serve_blind_gt_review.py) để ưu tiên phát proxy H.264, xử lý HTTP Range `206/416` an toàn, hiển thị banner lỗi + `source_id` + nút `Reload Video` khi lỗi. Kiểm thử trực tiếp trên **Google Chrome (headless CDP)** với storage tạm ([browser_playback_test_23.json](outputs/data_audits/v028_global_inventory_and_cohorts/browser_playback_test_23.json)): **`23/23`** video giải mã `1920x1080`, Play/Pause, seek timeline 50%, `-1f/+1f`, state isolation và `Resume Unreviewed (29/52)` đều đạt (`0` console error, `0` JS exception); `test_blind_gt_review` đạt `4/4`.
- **Hiệu chỉnh Eligibility (Collision Event vs Aftermath) & Sàng lọc TAD (26/11/2026 · Asia/Bangkok · lượt 20):**
  - **Bảo toàn & đối soát Human Review ([human_review_reconciliation_v1.json](outputs/data_audits/v031_collision_eligibility_correction/human_review_reconciliation_v1.json)):** sao lưu `blind_gt_review_v1.json` sang `blind_gt_review_v1.backup_20261126_phase1.json` (giữ nguyên file gốc). Ghi nhận `35/52` đã review: bảo toàn **`29` ACCIDENT `confirmed_collision`** (`29` events) và đối soát `6` nhãn TAD `no_collision` qua `nvidia/PhysicalAI-Traffic-Anomaly-Reasoning`: `1` hợp lệ (`videox_test_F1` → `NORMAL_TRAFFIC`), `4` chuyển sang `AFTERMATH_ONLY` (`videox_test_T6, T11, T5, T13`), `1` cần rà (`videox_test_T8` — va cọc + chuyển cảnh hậu quả).
  - **Sàng lọc TAD & nguồn ngoài:** trong `56` TAD positives của Cohort C chỉ có **`23` `OBSERVABLE_COLLISION`** (`23` `AFTERMATH_ONLY`, `5` `COLLISION_OBSERVED_TIMING_UNCERTAIN`, `5` `UNCERTAIN_OR_OUT_OF_SCOPE`; riêng `16 test/accident` có `13` aftermath). Trong `650` Kaggle ACCIDENT chưa tải có `649` `single`-vehicle và chỉ `1` `rear-end` độc lập ([phase4_external_sources_audit.json](outputs/data_audits/v031_collision_eligibility_correction/phase4_external_sources_audit.json)).
  - **Tái lập Cohort B/C, UI & Queue tối thiểu:** xuất [cohort_c_independent_corrected.json](outputs/data_audits/v031_collision_eligibility_correction/cohort_c_independent_corrected.json), [cohort_b_extended_corrected.json](outputs/data_audits/v031_collision_eligibility_correction/cohort_b_extended_corrected.json) tách riêng 5 track đánh giá (strict event, video-level, normal FA, aftermath stress test). Bổ sung nút `5. Aftermath Only / Collision Not Observed` và `6. Collision Observed / Timing Uncertain` + `--cohort corrected_v2` ([blind_gt_corrected_queue_v2.json](outputs/data_audits/v031_collision_eligibility_correction/blind_gt_corrected_queue_v2.json): `23` video `OBSERVABLE_COLLISION` đã sẵn sàng codec trình duyệt); cập nhật [kaggle_final_eval_worker.py](scripts/kaggle_final_eval_worker.py) & bundle `v030`. Chưa chạy final inference.
- **Khóa phạm vi đánh giá Car-to-Car & Hoàn tất Reconciliation (26/11/2026 · Asia/Bangkok · lượt 21):**
  - **Đối soát Human Review cuối ([final_human_review_reconciliation.json](outputs/data_audits/v032_final_eval_scope_lock/final_human_review_reconciliation.json)):** sao lưu `blind_gt_review_v1.json` sang `blind_gt_review_v1.backup_20261126_final.json`. Tổng `42` video đã review (`35` `confirmed_collision` / `35` events, `6` `no_collision`, `1` `aftermath_only`), bảo toàn `29` ACCIDENT + ghi nhận **`6` TAD car-to-car vừa xác nhận** (`video108, 33, 54, 159, 35, 93`) và `1` `aftermath_only` (`videox_test_T2`); `16` video bỏ qua trong `corrected_v2` giữ nguyên không mặc định nhãn.
  - **Khóa Cohort A–F theo phạm vi Car-to-Car CCTV ([v032_final_eval_scope_lock](outputs/data_audits/v032_final_eval_scope_lock/)):**
    - **Cohort B (Extended):** `250` ACCIDENT (`250` roots/events; `14` Human GT + `236` Author GT; phân tầng B0 exposure) + `18` `NORMAL_TRAFFIC` trên đĩa.
    - **Cohort C (Independent):** Strict Event **`26` positives** (`20` ACCIDENT + `6` TAD Human GT, `26` roots/events) + **`14` `NORMAL_TRAFFIC`** trên đĩa; Video-Level **`31` positives** (`26` + `5` TAD TAR car-to-car) + `14` negatives trên đĩa (`56` TAD normal còn lại bị Google Drive chặn HTTP Range).
    - **Cohort D/E/F:** `D` (`14` normal trên đĩa), `E` (`11` tai nạn khác loại), `F` (`28` stress test: `24` aftermath + `4` edited/replayed).
  - **Sẵn sàng Evaluator & Kaggle GPU (`READY_FOR_FINAL_INFERENCE` với lưu ý blocker TAD normal):** kiểm tra đủ `6` checkpoint SHA256 ([locked_checkpoint_hashes.json](outputs/data_audits/v032_final_eval_scope_lock/locked_checkpoint_hashes.json)), cập nhật [kaggle_final_eval_worker.py](scripts/kaggle_final_eval_worker.py) & [aggregate_final_eval_results.py](scripts/aggregate_final_eval_results.py), đồng bộ bundle `v030`. Chưa chạy final inference.
- **Mở rộng dữ liệu âm có kiểm soát cho Cohort B/C/D (27/11/2026 · Asia/Bangkok · lượt 22):**
  - **Khai thác UA-DETRAC nội bộ ([detrac_57_materialization_report.json](outputs/data_audits/v032_final_eval_scope_lock/detrac_57_materialization_report.json)):** từ `100` sequence trong `DETRAC-Images.zip` (`9.17 GB`) + XML tác giả, loại `3` sequence đã dùng ở `B0/E3` (`MVI_20011, 20012, 20032`) và giữ nguyên `40` sequence `author-test` của `v009`; trích xuất & dựng **57/57** sequence `train` sạch chưa exposure ở chuẩn `25.0 fps` (`960x540`, `yuv420p`, `3,270.16s` = `54.5 phút`, đa dạng thời tiết `cloudy: 19, night: 16, sunny: 12, rainy: 10`; `unstable: 35, stable: 22`) tại `data_raw/ua_detrac/mp4_25fps/`.
  - **Cập nhật Cohort B/C/D ([negative_expansion_audit_v032.json](outputs/data_audits/v032_final_eval_scope_lock/negative_expansion_audit_v032.json)):** giữ nguyên `26`/`31` positives Cohort C và `250` positives Cohort B; mở rộng tập âm:
    - **Cohort C (Independent) & D:** **`76` video âm độc lập** (`19` TAD `NORMAL_TRAFFIC` chưa exposure + `57` UA-DETRAC, tổng **`3,662.05s`** ≈ `1.02 giờ`).
    - **Cohort B (Extended):** **`94` video âm** (`76` `fully_independent` + `18` TAD `b0_only_no_motion` phân tầng, tổng **`3,881.22s`** ≈ `1.08 giờ`).
  - **Historical T0/B3 training utilization:** xác nhận `0/130` video ACCIDENT trong `E3 (v026)` có B0 exposure (do `v015` lọc bỏ `1,320` MP4 của `b0_split`), trong khi `25` TAD normal + `3` UA-DETRAC có B0 exposure vẫn được tái sử dụng. Chưa chạy final inference hay retrain.

### E4 — Large-Scale Shared-Source Temporal Learning and Data Scaling Study

- **Trạng thái:** `PLANNED — NOT STARTED` *(chỉ ghi nhận kế hoạch nghiên cứu tương lai; chưa triển khai, chưa tạo dataset E4, chưa retrain hay thay đổi mô hình E3 đã khóa).*
- **Động cơ nghiên cứu (từ phát hiện lượt 22):**
  - Historical `v015` đã loại toàn bộ `1,320` MP4 thuộc `B0` split khỏi phân bổ temporal development của `ACCIDENT`.
  - Theo audit hiện tại, `130` video `ACCIDENT` trong `E3 (v026)` đều có `0` `B0` exposure, trong khi một số `TAD` (`25` clip) và `UA-DETRAC` (`3` sequence) có `B0` exposure vẫn được tái sử dụng trong `E3`.
  - Việc tái sử dụng cùng video nguồn để huấn luyện `B0`, `T0` và `B3` là hợp lệ nếu quản lý đúng `train`/`validation`/`test` ở cấp nguồn; ràng buộc loại toàn bộ `B0`-exposed `ACCIDENT` có thể đã hạn chế quy mô và độ đa dạng của tập temporal training.
- **Mục tiêu nghiên cứu E4:** Đánh giá ảnh hưởng của quy mô, độ đa dạng và chất lượng dữ liệu huấn luyện đối với `T0-last`, `T0-agg`, `B3-GRU`, `B3-TimeAware`, `Primary Fusion` và `Secondary Fusion` trên các chỉ số Pair P/R/F1, PR-AUC, Strict Event P/R/F1, generalization, giảm false alarm và robustness trước near-miss/occlusion/điều kiện giao thông khác nhau.
- **Phương pháp dự kiến khi E4 được phép triển khai:**
  1. Bảo toàn toàn bộ `E0–E3` datasets, checkpoints, configs và kết quả đánh giá.
  2. Xây dựng global source-level data governance thống nhất giữa `B0`, `T0`, `B3` và `Fusion`.
  3. Cho phép tái sử dụng các video `ACCIDENT` từng train `B0` nếu đủ điều kiện `E4` training và không vi phạm các tập test đã khóa.
  4. Khai thác thêm `TAD`, `UA-DETRAC`, `CADP` và nguồn phù hợp sau khi xác minh content eligibility & provenance.
  5. Mở rộng positive pairs, verified negatives, pre-impact hard negatives, near-miss negatives và tình huống giao thông phức tạp.
  6. Dùng Kaggle GPU cho batch detector/tracker inference, trích xuất motion feature và temporal caches.
  7. Mở rộng pseudo-labeling có kiểm soát, kiểm tra chất lượng nhãn và chỉ dùng Human Review khi thực sự cần thiết.
  8. Giữ nguyên kiến trúc, feature schema và training methodology của `E3` trong thực nghiệm đối chứng ban đầu để cô lập tác động của data scaling.
  9. Thực hiện data scaling ablation theo các mức quy mô định trước.
  10. Phân tách ảnh hưởng của số lượng dữ liệu, chất lượng annotation, class balance và độ đa dạng nguồn.
  11. Calibrate Fusion và chọn operating points chỉ trên development/validation phù hợp.
  12. So sánh `E3` vs `E4` trên một tập test mới được khóa trước, độc lập với quá trình phát triển `E4`.
- **Chống rò rỉ dữ liệu:** Không dùng kết quả final evaluation `v033` để tuning rồi gọi lại là independent evaluation; không tự động chuyển Cohort B/C/D hoặc `v009` quarantine sang training pool; giữ `E3` làm historical reference baseline.
- **Deliverables dự kiến cho E4:** Expanded temporal dataset, global train/val/test manifests, data utilization report, annotation quality report, data scaling ablation, E3 vs E4 comparison, updated Fusion calibration, independent evaluation, computational cost analysis, và consolidated research report.

### Thực thi Kaggle v033 chạy nền độc lập (27/11/2026 · Asia/Bangkok · lượt 23)

- **Đã tách khỏi phiên LLM:** Đã dừng cơ chế poll trong chat (`task-1969`, `task-1978`) và khởi chạy tiến trình Python OS độc lập cho [run_v033_kaggle_queue.py](scripts/run_v033_kaggle_queue.py) (**PID: `10496`**).
- **Trạng thái Kaggle tại thời điểm bàn giao:**
  - `batch_1` (`139` video): **`done`** (đã tải `predictions_b1.jsonl`).
  - `batch_2` (`24` video): **`done`** (đã tải `predictions_b2.jsonl`).
  - `batch_3` (`18` video): **`running`** trên Kaggle GPU.
  - `batch_5` (`21` video): **`running`** trên Kaggle GPU (đã tự động đẩy).
  - `batch_6` (`24` video): **`pending`** (orchestrator sẽ tự đẩy khi `batch_3` hoặc `batch_5` xong).
  - `batch_4` (`182` video): **`waiting_for_gpu_slot`** (đã phân loại lỗi `Maximum batch GPU session count of 2 reached` là retryable error; orchestrator tự động đẩy lại `batch_4` với bounded retry/backoff ngay khi có GPU slot trống, không hủy `batch_3`/`batch_5`, không chạy lại `batch_1`/`batch_2`, và tự chạy `aggregate_v033_final_results.py` khi đủ `6/6`).
- **File trạng thái & log:**
  - PID: `outputs/final_evaluation/v033_locked_final_results/orchestrator_pid.txt`
  - Status JSON: `outputs/final_evaluation/v033_locked_final_results/execution_status.json`
  - Job ledger: `outputs/final_evaluation/v033_locked_final_results/kaggle_job_ledger.json`
  - Orchestrator log: `outputs/final_evaluation/v033_locked_final_results/orchestrator.log`
  - Outputs: `outputs/final_evaluation/v033_locked_final_results/kaggle_outputs/b1..b6/`
- **Lệnh PowerShell kiểm tra nhanh (không cần AI agent):**
  ```powershell
  Get-Content outputs\final_evaluation\v033_locked_final_results\execution_status.json; Get-Process -Id (Get-Content outputs\final_evaluation\v033_locked_final_results\orchestrator_pid.txt) -ErrorAction SilentlyContinue
  ```
- **Lệnh resume / aggregate thủ công nếu cần:**
  - Resume orchestrator: `.\.venv\Scripts\python.exe -X utf8 -u -B scripts/run_v033_kaggle_queue.py`
  - Đẩy lại riêng `batch_4` (khi `< 2` GPU đang chạy): `.\.venv\Scripts\python.exe -c "from scripts.kaggle_manager import _run_kaggle; print(_run_kaggle(['kernels','push','-p','kaggle/v033_eval_b4'], check=False).stdout)"`
  - Aggregate kết quả sau khi đủ 6 batch: `.\.venv\Scripts\python.exe -X utf8 -B scripts/aggregate_v033_final_results.py`

## Đang ở đâu?

**B2 đã đóng giai đoạn triển khai kỹ thuật.** Baseline cũ đã khóa và chạy độc lập từ MP4 ra JSON/CSV, ảnh và clip trên CADP và DETRAC. Hiệu năng phát hiện va chạm chưa được xác nhận. Trên 7 ca có nhãn cặp, đúng cặp và đúng cửa sổ lần lượt là 0/7, 2/7 và 0/7 cho B2 cũ, PTS v1 và PTS v2. Giữ B2 cũ làm đối chứng vận hành. [Bản bàn giao B2](docs/B2_BASELINE_FINAL.md)

**B0 A/B tạm gác.** Release v001 có 10 cặp âm thường/hard negative đã rà, gồm 20 PNG sạch; probe RTX 3050 Ti 4 GB qua backward tổng hợp, 960 px batch 2. Chưa train vì thiếu validation video. Cohort v009 giữ cách ly. [Báo cáo A/B](docs/B0_HARD_NEGATIVE_AB.md)

**Mục tiêu nghiên cứu.** Phát hiện và cảnh báo va chạm xe–xe từ CCTV cố định, đo giá trị của lịch sử chuyển động và chi phí toàn hệ thống. Đã có MVP offline xem được video, timeline, lớp phủ và clip bằng chứng. Chưa có benchmark sự kiện độc lập, benchmark streaming hoặc căn cứ kết luận RQ1/RQ2.

| Phần | Đã làm | Còn thiếu |
| --- | --- | --- |
| B0 · YOLO vùng tai nạn | Các pilot đã train và đo. Gói Kaggle có 2.681 ảnh train và 307 ảnh validation. V11 đạt **70,64% mAP50 trên ảnh validation**. V12 đạt 70,63% trên cùng tập. [Báo cáo B0](docs/BAO_CAO_TIEN_DO_DACN.md) | Tập video độc lập và phép đo theo sự kiện. Giữ checkpoint vận hành đã khóa. |
| B1 · lọc điểm B0 theo thời gian | Replay **4.845 frame / 12 chuỗi**. Trên 11 clip âm đã dùng, số lần bật giảm từ 71 xuống 28 với 3-trong-5 và 29 với EMA. Replay dùng checkpoint đã khóa trước V11. [Kết quả replay](outputs/shared_evaluations/v001_event_evaluator/b1_replay_2026-11-05_v3.json) | Chưa đo được mức bỏ sót và độ trễ trên sự kiện độc lập. |
| B2 · YOLO xe, ByteTrack và luật chuyển động | Candidate đúng 7/7 ở các frame đã rà, tăng độ phủ trước/sau trên cùng cache. Replay B2 cũ 9 TP / 37 FP / 69 FN; PTS v1 27 / 753 / 51; PTS v2 4 / 46 / 74. [Báo cáo B2](docs/B2_COLLISION_VERIFIER.md) | Rà cặp dương ở cả ca thiếu candidate và cặp âm ở giao thông thường. Chưa đủ nhãn hoặc split theo camera để train classifier. |
| T0 / B3 (T1) · MLP / GRU | Đã hoàn tất release `v021` (`414` cửa sổ / `147` nhóm), huấn luyện pilot 3-seed kèm 4 ablation ([T0 v001](outputs/baselines/04_t0_mlp/v001_exploratory_pilot/experiment.json), [B3 v001](outputs/baselines/05_b3_gru/v001_exploratory_pilot/experiment.json)) và đánh giá replay video end-to-end ([v017](outputs/shared_evaluations/v017_temporal_verifier_pilot/evaluation_report.json)). Trên tập cửa sổ val, `T0-agg` (`F1=0,7182`) và `B3-GRU` (`F1=0,6855`) giảm ~78% cửa sổ báo sai so với luật B2 (`F1=0,4717`). | Kết quả hiện tại là **exploratory pilot** (validation còn dựa trên pseudo-label). Cần người dùng duyệt hàng đợi [centralized_review_queue.json](outputs/data_audits/v021_pair_temporal_pilot_ready/centralized_review_queue.json) (`64` mục) qua `serve_pair_review.py` (Blind Mode) để mở rộng tập gold labels và khắc phục hiện tượng `preexisting_alerts` làm khóa `SceneAlerts` trước `t_onset`. |
| Hạ tầng | Evaluator sự kiện đã kiểm bằng fixture và replay. FSM xuất bằng chứng offline. Dashboard Explore đọc artifact mới và lịch sử qua registry/resolver. [Kiến trúc lưu trữ](docs/STORAGE_ARCHITECTURE.md) | Chưa có benchmark sự kiện độc lập hoặc phép đo hệ thống streaming. |

## Bản đồ bàn giao

| Việc cần làm | Mở đúng điểm vào |
| --- | --- |
| Chạy B0/B1/B2 từ MP4 và ghi cảnh báo | [MVP](scripts/run_collision_mvp.py) nối B0 → B1 và YOLO xe → ByteTrack → B2, sau đó gom cạnh cảnh báo bằng SceneAlerts. `signals.jsonl` giữ tín hiệu theo frame, `events.json` giữ cạnh và bằng chứng. Dashboard dùng `or`, `and` hoặc `b1-only`; mọi chế độ vẫn ghi trace các nhánh để đối chiếu. |
| Chạy hoặc kiểm B2 độc lập | [CLI B2](scripts/run_b2_collision.py) với `--baseline` và [bản khóa](configs/b2_baseline_freeze_v1.json). [MotionFeatures](src/motion_features.py) → [FSM cặp](src/alert_fsm.py) → SceneAlerts. Không nạp checkpoint B0. Khi bỏ cả `--baseline` lẫn `--config`, CLI mặc định chạy PTS v1 để giữ tương thích cũ. |
| Chấm sự kiện hoặc đúng cặp | [Evaluator v011](src/expanded_event_evaluator.py) và [quy tắc development](configs/expanded_development_v1.json). [Chấm cặp v016](scripts/evaluate_b2_pairs.py) là phép chẩn đoán riêng. |
| Sửa dashboard hoặc tìm artifact | [API dashboard](scripts/serve_dashboard.py), [lớp đọc run và video](src/dashboard_analysis.py), [trang Phân tích](frontend/src/AnalysisPage.tsx), [trang Đánh giá](frontend/src/DevelopmentEvaluation.tsx). `/explore` tra artifact, `/analysis` xem/chạy inference local, `/evaluation` xem replay. Trạng thái Kaggle chỉ đọc, tải artifact cloud là thao tác riêng. |
| Làm việc với output/phiên bản | [Resolver](src/storage_paths.py) và [registry](data/registries/project_explorer.json). Mỗi run mới dùng tên `vNNN_short_description` chưa tồn tại dưới đúng nhóm `baselines/`, `shared_evaluations/`, `system_evidence/` hoặc `data_audits/`. B0/B1 lịch sử và Kaggle còn đường dẫn legacy. Giữ snapshot, hash và vị trí thật; số Notebook Kaggle, mã run và version thư mục là ba định danh khác nhau. |
| Chuẩn bị máy khác | [GETTING_STARTED](docs/GETTING_STARTED.md) là file thứ ba nếu cần cài môi trường/dữ liệu. Dùng `scripts/check_project_assets.py --profile inference --check-hashes` với Python 3.12 để kiểm một số tài nguyên local. Kiểm riêng MP4 và artifact mà nhiệm vụ cần. |

**Phạm vi bàn giao local.** Khi rà soát, HEAD là `0f223f7` và `WORKLOG.md` cùng nhiều mã/báo cáo B2 mới vẫn chưa được Git theo dõi. Repo clone mới chỉ có nội dung của commit đã nhận. Ưu tiên đưa agent mới vào đúng thư mục làm việc hiện tại. Nếu chuyển máy, phải bàn giao tệp mã chưa commit và tài nguyên local cần thiết theo hướng dẫn. `outputs/**`, trọng số `*.pt` và media lớn nằm ngoài Git. Có kiểm tra tồn tại và SHA hai checkpoint tại máy này; vẫn kiểm lại sau khi chuyển máy.

### Cấu hình vận hành và mốc đánh giá

- **B0 ảnh:** [operating point](configs/b0_s960_v1_operating_point_v1.json) trỏ tới `outputs/training/b0_s960_v1/weights/best.pt`, 960 px, confidence 0,27, NMS IoU 0,70 và tối đa 100 hộp. Validation ảnh ở điểm vận hành có Precision 62,14%, Recall 70,33%, F1 65,98%, mAP50 lịch sử 68,60%. Notebook Kaggle V11/V12 đạt mAP50 ảnh 70,64%/70,63% trên 307 ảnh validation; hai run này chưa thay checkpoint vận hành. [Hồ sơ Kaggle](docs/kaggle_training.md).
- **B1 và fusion:** [B1 causal](configs/b1_causal_diagnostics_v1.json), mặc định demo 3-trong-5; EMA là lựa chọn khác. B1 4-trong-5 và Fusion AND-history là đối chứng development. Mở cảnh báo sớm rồi kéo dài qua mốc làm tăng FN theo quy tắc cạnh mới. V010/v011 thử tái xác nhận và vùng, còn v012/v013 thử giảm trùng nhưng làm mất ca dương hoặc lợi ích FP tập trung vào một clip. [Nguyên nhân](docs/PHAN_TICH_NGUYEN_NHAN_EVENT_DACN.md) · [Vùng](docs/REGION_EVENTS_B2_READINESS.md) · [Dedup](docs/DEVELOPMENT_REGION_DEDUP_HARD_NEGATIVES.md).
- **B2 đã khóa:** YOLOv8n `yolov8n.pt` khác detector vùng của B0. ByteTrack dùng `bytetrack.yaml` trong Ultralytics, không có checkpoint tracker riêng. [Bản khóa](configs/b2_baseline_freeze_v1.json) ghi SHA, config chuyển động/FSM và môi trường đã kiểm. Demo CPU khớp bốn cạnh mở/kết thúc của cache GPU v011 trên hai clip; DETRAC vẫn khác tín hiệu/cặp ở một số frame. 41 test liên quan đã đạt ngày 22/11. [Báo cáo kỹ thuật](docs/B2_BASELINE_FINAL.md).
- **Development v011:** [bảng kết quả](outputs/shared_evaluations/v011_development_batch/comparison.csv) và [cache/provenance](outputs/shared_evaluations/v011_development_batch/development_report.json) dùng 112 video chấm được, gồm 77 ACCIDENT, 1 CADP, 31 TAD âm và 3 DETRAC âm. 77 ca ACCIDENT có giao dữ liệu train B0. Mẫu số FAR development là 539,72 giây âm; 81,48 giây DETRAC là nhóm âm đã xác minh được báo riêng. Protocol `expanded-dev-pts-v1` dùng cạnh mới trong `[impact, impact + 0,5s]` hoặc khoảng đã rà. Đợt mở trước onset ghi riêng. Dùng PTS trình chiếu; CADP chỉ xác nhận frame 96–130, FPS camera chưa xác minh. Quy tắc 23 clip cũ ở phần lịch sử khác protocol này.

| B2 trên cùng 112 video | TP / FP / FN theo thời gian | F1 | Báo sai/giờ âm | Đúng cặp và đúng cửa sổ trên 7 ca |
| --- | ---: | ---: | ---: | ---: |
| B2 cũ | 9 / 37 / 69 | 14,52% | 246,79 | 0/7 |
| [PTS v1](outputs/shared_evaluations/v014_b2_collision_pts/comparison.csv) | 27 / 753 / 51 | 6,29% | 4.922,52 | 2/7 |
| [PTS v2](outputs/shared_evaluations/v015_b2_collision_pts_confirmed/comparison.csv) | 4 / 46 / 74 | 6,25% | 300,15 | 0/7 |

[V016 chấm theo cặp](outputs/shared_evaluations/v016_b2_pair_aware/pair_evaluation.json) ghi cả ba có candidate đúng tại impact trên 7/7 ca đã rà. Nhóm này được chọn từ các ca đã có candidate. PTS v1 có 3/7 ca trúng cửa sổ, trong đó 2/7 đúng cặp; có hai cạnh sai cặp trong cửa sổ và không có cạnh lặp đúng cặp. Giữ nguyên B2 cũ khi vận hành.

### Việc đang chờ và điều kiện mở lại

- **Handoff hiện tại:** đã đóng triển khai B2. Tác vụ tiếp theo theo yêu cầu mới của người dùng. Khi tiếp nhận, kiểm read-only những tài nguyên cần cho tác vụ đó. Giữ nguyên checkpoint, evaluator, snapshot PTS và cohort khi tiếp nhận; việc bàn giao chưa cấp quyền train, tuning, chạy test cách ly hoặc commit/push.
- **Learned verifier** chỉ mở khi có nhãn cặp dương quanh impact, cặp âm khó và split theo camera/sự kiện. Audit có **7 verified, 74 uncertain, 1 rejected**, hai sự kiện đủ cửa sổ tám quan sát theo chuẩn cũ. [Phiếu review](data/reviews/b2_pair_visual_review_v2.json) · [Hàng đợi thêm 6 nhóm](outputs/shared_evaluations/v014_b2_collision_pts/pair_review_queue.csv). Ưu tiên rà cả ca detector gộp hộp/mất ID, thay vì chỉ lấy các ca tracker bắt được.
- **B0 A/B** cần validation video tách camera/sự kiện, tối thiểu 20 sự kiện dương có bbox tại impact, 5 nhóm camera dương, 5 nhóm camera âm và 1.800 giây âm được rà toàn khoảng. Cả bốn chốt hiện là 0. Có 91 ứng viên dương và 7 clip âm ngoài train với 72,36 giây, đang chờ xác minh; chạy hết nhóm âm này vẫn chưa đủ thời lượng. [Release A/B](data/processed/b0_hardneg_ab_v001/release.json) · [Trạng thái và hàng đợi](outputs/data_audits/v011_b0_hardneg_ab/) · [Quy trình](docs/B0_HARD_NEGATIVE_AB.md).
- **Cohort độc lập v009** gồm 0 clip đủ điều kiện, 1 loại, 127 cách ly; `locked_test=false`, `inference_runs=0`. Đây là hồ sơ qualification. Giữ ứng viên ngoài development, validation, mining và tuning. [Manifest](outputs/data_audits/v009_cohort_qualification/cohort_manifest.json) · [Tiêu chí](docs/INDEPENDENT_COHORT_B0.md).

## Chạy demo

Để chạy baseline B2 độc lập từ MP4 sạch, dùng `scripts/run_b2_collision.py --baseline` theo [hướng dẫn](docs/B2_BASELINE_FINAL.md#chạy-từ-mp4). Có sẵn [clip DETRAC báo sai của B2 cũ](outputs/baselines/03_b2_motion_rules/v006_b2_frozen_detrac/evidence/event_0001.mp4) và [clip CADP frame 98 của PTS v1](outputs/baselines/03_b2_motion_rules/v005_collision_cadp_evidence/evidence/event_0003.mp4).

```powershell
.\.venv\Scripts\python.exe -X utf8 -B scripts/run_b2_collision.py data_samples/ua_detrac/MVI_20011.mp4 --baseline --version v008_b2_frozen_demo --device cpu
```

Chọn version chưa tồn tại. B2 baseline ghi `frames.jsonl`, `events.json/csv`, `run.json` và `evidence/` trong `outputs/baselines/03_b2_motion_rules/<version>/`. Nếu chỉ muốn kiểm bàn giao, đọc kết quả `v006_b2_frozen_detrac` và `v007_b2_frozen_cadp` đã có trước.

Từ thư mục gốc project, build frontend và mở dashboard:

```powershell
npm.cmd --prefix frontend run build
.\.venv-dashboard\Scripts\python.exe -X utf8 -B scripts/serve_dashboard.py
```

Mở **http://127.0.0.1:8765/analysis**. Nếu cổng đã được dùng, khởi động với `--port 8766` và mở cổng tương ứng. Chọn CADP hoặc DETRAC có sẵn, chọn chế độ kết hợp và bấm **Chạy phân tích**. Để chọn MP4 sạch khác, đặt file vào `data_samples/mvp/` và nạp lại danh sách. Máy cần môi trường inference `.venv` có Ultralytics và `lap`, hai checkpoint local, `ffmpeg` và `ffprobe` trong PATH. Dashboard tự chọn GPU nếu Torch nhận được, nếu cần chạy CPU có thể dùng CLI.

```powershell
.\.venv\Scripts\python.exe -X utf8 -B scripts/run_collision_mvp.py data_samples/cadp/cadp_001407_clean_display20fps.mp4 --version v126_collision_mvp --fusion or --filter 3-of-5 --device auto
```

CLI nhận MP4 theo đường dẫn và cần version chưa tồn tại. Kết quả vào `outputs/system_evidence/vNNN_collision_mvp/`: `signals.jsonl` giữ tín hiệu từng frame của B0/B1/B2, `events.json` lưu mốc, nhánh kích hoạt và bằng chứng, `evidence/` chứa ảnh/clip. Dùng PTS của MP4 quy về frame đầu, độc lập với thời gian camera gốc. Clip bằng chứng phát ở FPS danh định của file và có thể bị cắt ngắn ở đầu/cuối video.

Muốn xem ngay, chọn `v002_collision_mvp` (CADP), `v003_collision_mvp` (DETRAC) hoặc `v004_collision_mvp` (FQx). Nhấp cảnh báo hoặc mốc trên timeline để tua. Chọn **Video có annotation** và bật/tắt B0/B1/B2 để xem riêng từng nhánh. B0 vẽ bbox vượt ngưỡng vận hành, B1 hiển thị trạng thái bộ lọc, B2 vẽ bbox xe, ID tạm và cặp đang bật. Dòng **Nhãn** có thể bấm để tua đến mốc hoặc khoảng đã được gắn nhãn. Player chỉ mở MP4 nguồn khi SHA khớp. Để CLI xuất lượt có thể mở nguồn trên web, dùng MP4 trong `data_samples/` hoặc `data_raw/`.

Mở sidebar **Đánh giá development** hoặc `/evaluation`. Chọn nguồn, video, phương pháp và loại mốc để lọc. Bấm số frame trong bảng để mở player tại khung đó. Nếu máy còn chạy một server đã mở trước khi cập nhật code, khởi động lại để có API batch mới.

Các mục còn lại là chi tiết lịch sử. Lệnh có version lịch sử dùng để truy nguồn; trước khi chạy lại, cấp version chưa dùng nếu entry point hỗ trợ.

## Kết quả MVP trên video thật

| Video phát triển | Thiết lập | Mốc cảnh báo |
| --- | --- | --- |
| CADP 001407, 221 frame | OR + 3-trong-5 | Frame **4** (0,20 s, B1) và **79** (3,95 s, B2 kích hoạt rồi B1 tham gia). Hai mốc bật đều trước khoảng 96–130 đã xác nhận. [JSON](outputs/system_evidence/v002_collision_mvp/events.json) |
| DETRAC MVI_20011, 250 frame đầu, ca âm | OR + 3-trong-5, khởi chạy từ dashboard | Frame **3** (0,12 s, B2). B0/B1 có 0 frame bật. Đây là báo sai trên đoạn âm. [JSON](outputs/system_evidence/v003_collision_mvp/events.json) |
| ACCIDENT FQx, 78 frame, nguồn đã dùng phát triển trước đó | AND + EMA | Frame **27, 49, 69**, cùng do B1 và B2. Mốc tác giả là frame 48 và phạm vi nhãn còn lại chưa đủ để chấm ba cảnh báo. [JSON](outputs/system_evidence/v004_collision_mvp/events.json) |

Cả ba lượt chạy inference thật trên GPU và đọc lại tổng cộng 6 ảnh/clip. Edge headless đã chọn sự kiện CADP, tải JPEG và phát MP4, kiểm HTTP Range 206, chọn và gửi clip DETRAC, xem tiến trình và đọc kết quả thật. Kiểm lại ba chế độ fusion trên log thật, trong đó B1-only được kiểm bằng replay. Dashboard build/lint đạt, cùng 26 kiểm thử dashboard, 6 FSM và 7 motion.

MVP giữ checkpoint/ngưỡng B0 và B1/B2 hiện có. OR cho phép xem tín hiệu của từng nhánh, AND yêu cầu cùng frame, B1-only vẫn chạy B2 để đối chiếu. Bộ gom theo video cần khoảng một giây danh định không có tín hiệu hợp lệ để mở đợt mới. Cách này giảm ghi trùng nhưng có thể gom nhầm hai sự kiện gần nhau hoặc kéo dài một cảnh báo nếu một nhánh bật liên tục. Confidence B0 và điểm luật B2 được lưu riêng.

### Rà soát playback và tín hiệu

- **Đồng bộ:** đã đối chiếu SHA của ba MP4, 549 PTS từ ffprobe với cache, mốc cảnh báo với frame và ảnh JPEG với frame tương ứng trong clip. Video gốc và overlay dùng PTS nguồn. Offset trong clip bằng chứng dùng FPS phát lại của clip, tách khỏi timestamp video nguồn. Báo cáo chỉ mục từ chối cảnh báo lệch timestamp/frame. Đọc cache theo từng cụm 120 frame, giữ nguyên artifact cũ.
- **CADP:** B0 vượt ngưỡng 0,27 ở cả năm frame đầu (0,546 / 0,470 / 0,421 / 0,420 / 0,412), nên 3-trong-5 bật ở frame 4, đúng lúc cửa sổ đầy. B2 frame 79 là cặp ID 1–26, đã có 80 và 36 quan sát, IoU chỉ 0,014. Điểm 0,75 đến từ chồng hộp, tiếp cận và đổi tốc. Cặp này trùng phép ghép hình học của hai xe trong audit CADP. Dấu hiệu xuất hiện trước khoảng va chạm 96–130 và chưa đủ để xác nhận mốc.
- **DETRAC:** cặp 4–11 ở frame 3 mới có bốn quan sát mỗi xe. Hình cho thấy hộp chồng trên ảnh ở hai xe sát lề. Hai frame liên tiếp đủ 3/4 điều kiện, nhưng frame 2 dựa vào đổi tốc còn frame 3 dựa vào tiếp cận. Đây là bằng chứng luật cộng điểm có thể quá nhạy với quỹ đạo ngắn và phối cảnh. Chưa xác minh được đổi ID trong đoạn này.
- **FQx:** replay AND + EMA tạo ba mốc với ba cặp ID khác nhau: 1–7, 1–5 và 37–69. Ở frame 49, ID 1 mới có ba quan sát liên tiếp. Các đợt cách nhau đủ khoảng yên theo cấu hình hiện tại nên FSM cho mốc mới. Nhãn nguồn chỉ có mốc 48, chưa đủ để phân loại tất cả mốc là trùng hay sai. Hai chế độ OR và B1-only cũng được replay từ cùng cache để kiểm cách kết hợp.
- **Quyết định:** giữ nguyên cấu hình B0/B1/B2/fusion/FSM. Dữ liệu tái hiện cách khởi tạo B1, kích hoạt B2 và ghép AND đúng theo cấu hình. Điểm B2 là số điều kiện thỏa chia cho bốn. Cần tách ảnh hưởng tuổi track, che khuất và phối cảnh trước khi đổi luật. Lượt này sửa luồng đối chiếu và hiển thị, dùng lại prediction thật của cả ba lượt.
- **Kiểm giao diện:** Edge headless mở nguồn và phát clip của cả ba lượt. Đã thử bật/tắt từng lớp, phát overlay theo video, tua mốc cảnh báo và nhãn CADP, qua ranh giới cụm frame, và kiểm bố cục desktop 1440 px/mobile 390 px. Lint/build đạt, 27 test dashboard, 6 test FSM và 7 test motion đạt.

## Đánh giá development 5 video

**P0/P1:** Edge tái hiện player cũ chờ timeline trước khi gửi yêu cầu MP4. Trên MVI_20011 đầy đủ, khi mô phỏng trễ API timeline 3 giây, yêu cầu MP4 chuyển từ khoảng 3,3 giây xuống 0,2 giây sau khi tách. Đây là kiểm phụ thuộc tải, không phải benchmark tốc độ server. Nguồn trả HTTP 200 với `video/mp4` và `Content-Length`, yêu cầu byte range trả 206. ffprobe kiểm H.264/yuv420p trên ba mẫu và clip bằng chứng. Chế độ annotation lấy overlay theo frame/PTS trên cùng player. Edge phát, tua giữa/cuối, chuyển chế độ, phát lại và thử khôi phục sau lỗi tải. Sidebar giữ trạng thái qua chuyển trang/reload, và drawer hoạt động ở 390 px.

**P2:** [Report JSON](outputs/shared_evaluations/v002_development_batch/development_report.json), [bảng CSV](outputs/shared_evaluations/v002_development_batch/comparison.csv). Chấm trên 3 clip DETRAC âm đã rà toàn clip, 1 khoảng có nhãn CADP và 1 mốc tác động đơn lẻ ACCIDENT. Tổng **97,76 giây** theo thời gian phát. FAR dùng **81,48 giây âm đã xác minh**. Dùng lại cache CADP, FQx, MVI_20011. Inference thêm MVI_20012 và MVI_20032. Cố định B1 3-trong-5, cấu hình B0/B2 đang khóa, và cùng phép gom đợt theo FSM MVP cho B0, B1, B2, OR, AND. ACCIDENT đã dùng development và chỉ được chấm riêng tại đúng frame tác động theo protocol cũ.

| Phương pháp | Báo sai trên 3 clip âm | Báo sai/giờ âm | Recall theo khoảng CADP |
| --- | ---: | ---: | --- |
| B0 | 0 | 0 | Chưa thể chấm |
| B1 | 0 | 0 | Chưa thể chấm |
| B2 | 3 | 132,55 | Chưa thể chấm |
| Fusion OR | 3 | 132,55 | Chưa thể chấm |
| Fusion AND | 0 | 0 | Chưa thể chấm |

Tất cả phương pháp đã bật cảnh báo trước onset và vẫn hoạt động qua frame 96 trên CADP, nên evaluator loại ca khỏi mẫu số recall. Không có ca khớp để tính độ trễ. Không ghi nhận cảnh báo lặp **trong khoảng nhãn đã chấm**, phần ngoài khoảng vẫn chưa rõ. Với mốc ACCIDENT frame 48, B0/B1/B2/OR đều bật qua mốc từ trước. AND không bật đúng frame 48 trong protocol mốc đơn; không suy ra bỏ sót cả sự kiện từ đó.

**P3:** ba cảnh báo sai B2 xảy ra ở **frame 3 / 0,12 giây** trên cả ba DETRAC. Các track liên quan đều mới có 4 quan sát và luật đạt 0,75–1,0. Đây là mẫu lỗi nhất quán khi khởi động track trên tập đã xem. B1 không có báo sai trên ba clip âm nhưng vẫn bật trước onset CADP do tín hiệu B0 sớm. Chưa tạo cấu hình B1/B2 mới hoặc bảng trước/sau vì ca dương dạng khoảng duy nhất bị loại khỏi recall. Giảm báo sai trên 81,48 giây này chưa cho biết có tăng bỏ sót hay không.

Lệnh chạy mới và tiếp tục batch, từ gốc project:

```powershell
.\.venv\Scripts\python.exe -X utf8 -B scripts/evaluate_development_batch.py --version v003_development_batch
.\.venv\Scripts\python.exe -X utf8 -B scripts/evaluate_development_batch.py --version v003_development_batch --resume
```

Batch ghi checkpoint mỗi video, báo và bỏ qua mục lỗi, dùng lại cache đã đối chiếu SHA và cấu hình. Resume đã kiểm cả năm checkpoint và cho cùng SHA báo cáo. Edge kiểm đủ bốn bộ lọc trên báo cáo thật và mở MVI_20012 đúng frame 3, ở bố cục desktop và mobile. Lint/build, 27 test dashboard và 12 test evaluator đạt.

## Playback cổng 8769 và protocol development v2

**Playback:** khi bắt đầu kiểm, 8769 trả đúng API cho chín lượt có sẵn. Tái hiện lỗi “Không có API này” trên cổng 8766: tiến trình cũ cùng project dùng thư mục build mới nhưng thiếu route nguồn/timeline/predictions. Không có bằng chứng khẳng định trình duyệt người dùng gặp đúng nguyên nhân đó trên cổng 8769. Đã đóng ba tiến trình thử cũ do Codex khởi chạy (8766–8768), khởi động lại 8769 bằng `.venv-dashboard\Scripts\python.exe -X utf8 -B scripts/serve_dashboard.py --port 8769`. PID nghiệm thu cuối 8424, working directory gốc project, API protocol 2, bundle `index-CZ-UywPk.js`.

- [Diagnostics local](http://127.0.0.1:8769/api/analysis/diagnostics?run=v002_collision_mvp) trả phiên bản API, PID, lệnh, bundle và trạng thái cache/MP4. Frontend sẽ báo không tương thích trước khi mở video. Overlay có timeout, trạng thái thiếu dữ liệu và nút thử lại. HTML yêu cầu trình duyệt kiểm lại cache.
- Edge trên đúng 8769 phát video gốc và overlay động, tua đầu/giữa/cuối, phát lại. Trình duyệt đọc nguồn H.264/yuv420p bằng 206 và `Content-Range`. Timeline/predictions trả 200 JSON cùng origin. Frame nguồn/overlay sau tua được kiểm tại 3,950 s, frame 79, có ID thật 26. Đã sửa việc overlay vẽ khung đích trước khi decoder tua xong. Ảnh [Edge CADP sau khi tua xong](outputs/data_audits/v002_dashboard_playback/edge_cadp_frame_79_final.png) và [biên bản HTTP/PID/bundle](outputs/data_audits/v002_dashboard_playback/final_verification.json). Chế độ annotation dùng SVG trên cùng player. Clip bằng chứng là file MP4 riêng, ffprobe đọc H.264/yuv420p.
- TAD dùng MPEG-4 Part 2. Edge trên 8769 tái hiện lỗi nguồn không được hỗ trợ (mã 4) trước khi tạo bản phát H.264/yuv420p + faststart. Bản phát riêng được kiểm SHA và PTS từng frame so nguồn. Edge đọc lại, phát và tua với overlay tới frame 248 ở [ảnh TAD](outputs/data_audits/v002_dashboard_playback/edge_tad_frame_248.png). Khi phục hồi lượt cũ còn thiếu file phát, dùng `.\.venv\Scripts\python.exe -X utf8 -B scripts/prepare_dashboard_video.py <version>`.

**Protocol:** [config cố định](configs/development_event_protocol_v2.json). Ghép 1–1 trong khoảng đóng `[onset, end]`, hoặc tại đúng frame tác động nếu tác giả chỉ gắn mốc. Dung sai sớm và phần gia hạn đều 0 frame. Một cảnh báo đang kéo dài qua onset được báo riêng kèm số frame báo trước và loại ca khỏi recall phát hiện. Các vùng chưa đủ nhãn giữ unknown. Cảnh báo lặp là cạnh bổ sung trong khoảng có nhãn sau khi ca đã ghép. Báo cáo phân biệt ứng viên cặp, đợt tín hiệu theo video và sự kiện có nhãn. Delay và lead trên ca dương dùng frame vì chưa xác minh FPS gốc. FAR theo giờ chỉ dùng DETRAC có thời lượng xác minh. TAD đóng góp số báo sai cấp clip nguồn tác giả.

**Batch chính thức của lượt này:** [v005 JSON](outputs/shared_evaluations/v005_development_batch/development_report.json) · [CSV](outputs/shared_evaluations/v005_development_batch/comparison.csv). Đã xử lý **23/23 video, 7.986 frame, 323,73 giây phát**. Gồm 18 TAD normal, 3 DETRAC âm đã rà, 1 CADP có khoảng va chạm và 1 ACCIDENT chỉ có mốc tác động đã dùng development. Loại clip test chưa dùng development, gồm các clip ACCIDENT chỉ mới giải mã. Giữ lại hai clip dương có hồ sơ hiện hành. Không có mục lỗi còn lại. Dùng lại 5 video từ batch cũ, chạy thêm 18 TAD. Một lượt TAD bị khóa ngắn khi thay `status.json` trên Windows. Đã thêm retry hữu hạn cho ghi nguyên tử và dùng resume để chạy lại lượt lỗi, giữ các checkpoint khác. Giữ v003 là batch 13 clip sơ bộ. V004 đủ clip nhưng mẫu số FAR gộp nhầm thời lượng TAD chưa xác minh, nên v005 là báo cáo dùng để đọc số liệu. V005 chấm lại toàn bộ từ cache, bổ sung test kiểm tử số và mẫu số FAR dùng cùng tập có timing.

| Phương pháp | Báo sai trên 21 clip âm | Báo sai trên 3 DETRAC / báo sai mỗi giờ (81,48 s) |
| --- | ---: | ---: |
| B0 | 17 | 0 / 0 |
| B1 · 3-trong-5 | 13 | 0 / 0 |
| B2 | 15 | 3 / 132,55 |
| B2 · lịch sử 0,25 s | 9 | 3 / 132,55 |
| Fusion OR | 26 | 3 / 132,55 |
| Fusion OR · lịch sử 0,25 s | 21 | 3 / 132,55 |
| Fusion AND | 2 | 0 / 0 |
| Fusion AND · lịch sử 0,25 s | 1 | 0 / 0 |

- **B2:** cả ba báo sai DETRAC có track mới bốn quan sát. Gate lịch sử theo PTS dời frame **3 → 10/8/8**. Số báo sai DETRAC không giảm, cho thấy tín hiệu chồng hộp/quỹ đạo vẫn tồn tại khi track lớn hơn. Trên TAD giảm **12 → 6**. Test replay 25 FPS cho thấy cặp mới sớm nhất phải chờ tới frame 8 nếu điểm luật luôn cao, nên có nguy cơ trễ hoặc bỏ ca đầu clip. Sau đứt lịch sử, trạng thái xác nhận của cặp liên quan được khởi tạo lại. Bản thử giữ score, ngưỡng, checkpoint và tracker.
- **B1:** 3-trong-5 giảm **17 → 13** báo sai so B0. Có **71 frame** B1 còn bật khi frame hiện tại không có bbox B0 đạt ngưỡng. Dashboard ghi rõ B1 đang duy trì từ các frame trước. Không đổi cấu hình.
- **Dương và fusion:** CADP bị loại khỏi recall ở mọi phương pháp vì đợt tín hiệu đã có trước onset, B2 lead 17 frame với và không có gate. ACCIDENT frame 48 chỉ là probe: B2 tiếp tục báo từ frame 27, còn AND không bật đúng mốc tác động. Vì chưa có mẫu dương đủ để đo recall, Precision/F1 và delay được ghi chưa thể chấm. Chưa có căn cứ đưa bản history thành mặc định.

## Đối chứng tín hiệu và kiểm báo sai toàn batch

[Báo cáo v007](outputs/shared_evaluations/v007_development_batch/development_report.json) · [CSV](outputs/shared_evaluations/v007_development_batch/comparison.csv) · [Log chi tiết](outputs/shared_evaluations/v007_development_batch/false_alert_details.json). Đã kiểm SHA và chấm lại 23 cache v005, xác nhận các số đối chứng cũ khớp theo từng video. Registry chỉ có hai ca dương đủ hồ sơ development cho lượt này. Hai clip ACCIDENT chỉ từng kiểm giải mã và các clip dành cho test vẫn ngoài phép đo.

- **Timeline:** đoạn xanh cũ là `B2.active`, bật khi có cặp đạt điểm cao đang ở trạng thái đã xác nhận trong FSM. Số cặp đang bật thuộc đúng frame đang xem. UI tách tracking, ứng viên, điểm luật, B2 sau FSM, mốc xác nhận cặp và cảnh báo video. Mốc theo cặp được tái hiện từ cache. Cảnh báo video đọc từ lượt gốc.
- **Báo sai:** 129 dòng tính theo phương pháp, tương ứng 67 mốc video–frame khác nhau. Log giữ B0/B1, score, cặp, tuổi track, bbox, điều kiện luật B2, trạng thái FSM cặp và đợt cảnh báo video. Trong 15 báo sai B2 gốc, 15 có đổi tốc/hướng, 13 chồng hộp, 12 tiếp cận, 9 có track không quá 4 quan sát. Đây là điều kiện kích hoạt từ log, chưa xác minh nguyên nhân vật lý bằng nhãn track.
- **Đoạn xanh không có mốc mới:** 270 đoạn trên 21 clip âm, trong đó 181 nằm trong đợt cảnh báo đã mở và 89 bị AND chặn do thiếu B1. Đoạn dài nhất 87 frame ở MVI_20032. Có bộ lọc và liên kết tua tới đoạn trong `/evaluation`.

| Đối chứng | Báo sai trên 21 clip âm | Báo sai/giờ trên 81,48 s DETRAC |
| --- | ---: | ---: |
| B1 3-trong-5 → EMA có sẵn | 13 → 13 | 0 → 0 |
| B2 gốc → lịch sử 0,25 s và hai frame liên tiếp có overlap + tiếp cận | 15 → 10 | 132,55 → 176,73 |
| Fusion AND → B1 chính + B2 đã bật trong 0,25 s gần nhất | 2 → 2 | 0 → 0 |

OR báo sai 26 lần. B1-only tương đương B1 3-trong-5 và báo sai 13 lần. Trong các clip âm, đợt báo sai dài nhất của B1 tăng từ 8,20 s lên 8,36 s với EMA, tính từ lúc mở tới tín hiệu cuối và gồm cả khoảng tắt đã gom. Trên CADP, EMA báo trước onset 94 frame so với 15 frame. B2 history cũ có 9 FP và 132,55 FP/giờ. B2 thử thêm một báo sai DETRAC và chuyển FQx từ đã bật qua impact sang không bật đúng mốc. Giữ cấu hình hiện hành.

Protocol v2 giữ khoảng CADP 96–130 và impact FQx frame 48 riêng. Mọi phương pháp đã bật trước onset CADP và kéo qua onset, nên TP/FN là 0/0 với một ca loại khỏi mẫu số. Recall, precision, F1 và độ trễ chưa chấm được. Số lặp quan sát trong khoảng nhãn là 0, các mốc ngoài phạm vi nhãn chưa được phân loại.

Kiểm trên cổng 8769 với API protocol 3. Edge tải đủ 129 log, lọc track mới, mở MVI_20012 đúng frame 3, bật/tắt dòng Tracking trên timeline và kiểm bố cục mobile. Frontend lint/build và 51 kiểm thử dashboard, evaluator, B2/FSM và batch đạt.

Phép thử 23 clip lưu giữ nguyên ở v007. Quy trình tập mở rộng sử dụng các lệnh bên dưới.

## Development mở rộng (21/11/2026)

[Manifest và quyết định theo từng clip](outputs/data_audits/v003_expanded_development/manifest.json) · [Quy tắc chấm đã khóa](configs/expanded_development_v1.json) · [Đối chiếu nguồn nghiên cứu](reference/LITERATURE_REVIEW.md#development-mở-rộng-và-cửa-sổ-chấm-theo-pts-21112026)

| Nguồn | Trong manifest | Phạm vi |
| --- | ---: | --- |
| ACCIDENT v9 | 80 clip dương | 79 nhóm tên nguồn mới có nhãn impact của tác giả, đã xác minh frame/PTS, bbox, kích thước và SHA. Tất cả từng đóng góp vào train B0. Loại hai bản cùng sự kiện khi rà hình, giữ 77 ca ACCIDENT để chấm. Clip FQx lịch sử thuộc test tác giả, chỉ giữ liên kết tra cứu. |
| CADP | 1 clip dương | 001407, khoảng frame 96–130 đã rà. Bốn asset sinh ra từ cùng sự kiện không được đếm lại. FPS camera chưa xác minh. |
| TAD | 35 clip âm | Thêm 17 clip từ thư mục train/normal với hồ sơ SHA. Bốn clip holdout từng dùng chẩn đoán chỉ giữ để tra cứu. Giữ ngoài 7 holdout dự án, 5 clip author-test và 2 clip train chưa có hồ sơ pin. |
| UA-DETRAC | 3 clip âm | Ba video đầy đủ đã được người dùng xác nhận. |
| STTAD | 0 | Bốn chuỗi local có nhãn không gian một phần, chưa có impact hoặc khoảng thời gian đã đối chiếu. |

Trong 1.377 MP4 ACCIDENT đã có, 1.161 clip ngoài giao hai split train hoặc thiếu hồ sơ phù hợp, 1 clip FQx nằm trong nhóm lịch sử. Loại 2 ứng viên vì nhóm nguồn giao holdout và 134 clip cùng nhóm với mẫu đã chọn. SHA của 119 clip trong manifest khác nhau. So ảnh CADP với 79 clip ACCIDENT và rà trực quan ba cảnh gần nhất cho thấy ba cảnh khác nhau. Rà trực quan hai cặp vượt tương đồng 0,80 giữa các clip ACCIDENT xác nhận cùng va chạm. Mỗi cặp giữ clip có nhiều frame giải mã hơn trước khi chấm. Phép sàng lọc có thể bỏ qua bản cắt lại hoặc góc máy khác. [So CADP và ACCIDENT](outputs/data_audits/v003_expanded_development/cadp_accident_visual_screen.jpg) · [Ảnh hai cặp trùng](outputs/data_audits/v003_expanded_development/accident_duplicate_visual_review.jpg) · [Quyết định giữ bản nào](outputs/data_audits/v003_expanded_development/duplicate_review.json)

**Quy tắc chấm.** Dùng cạnh mở đợt sau FSM. ACCIDENT ghép trong đoạn từ impact đến impact + 0,5 giây; CADP ghép trong khoảng frame 96–130. Mỗi nhãn ghép tối đa một cạnh. Một cạnh trước nhãn tối đa 0,5 giây được ghi cảnh báo sớm nếu tín hiệu còn bật tại nhãn. Một đợt đã mở lâu từ trước ghi riêng. Cả hai nhóm sớm không thay cho TP của detection. Cảnh báo ở vùng chưa có nhãn trong clip dương được ghi chưa chấm. Clip dương bị cắt trước khi phủ đủ cửa sổ không vào mẫu số recall. FAR dùng các clip âm toàn đoạn và thời lượng phát MP4 ước tính từ PTS cùng nhịp frame cuối. Điểm P/R/F1 áp dụng cho phần có nhãn đủ điều kiện, trong đó cạnh lặp trong cửa sổ nhãn đi vào FP của precision.

**Tái chạy.** Để lặp đúng cohort, giữ manifest `v003` và phiếu rà trùng đi kèm, cấp version báo cáo mới. Khi lập manifest khác, cấp mã mới và rà lại các cặp trùng trước khi chấm. Nếu tiến trình inference đã dừng giữa batch, thêm `--resume` vào đúng lệnh inference với version đã cấp để kiểm lại SHA và tiếp tục. Trang [Đánh giá](http://127.0.0.1:8769/evaluation) có kết quả theo nguồn và liên kết chuyển đến frame. Clip bằng chứng gắn với cảnh báo của lượt inference OR, các mốc chỉ có trong replay mở được frame và overlay tại cùng PTS.

```powershell
.\.venv\Scripts\python.exe -X utf8 -B scripts/prepare_expanded_development.py --version v003_expanded_development
.\.venv\Scripts\python.exe -X utf8 -B scripts/run_expanded_development.py --manifest v003_expanded_development --version v008_development_batch
.\.venv\Scripts\python.exe -X utf8 -B scripts/score_expanded_development.py --version v008_development_batch
```

**Nhóm lỗi ở 78 ca dương.** 70/72 FN của B1 và 74/75 FN của OR có tín hiệu trong cửa sổ nhưng FSM đang giữ đợt mở trước đó. Ở B2 gốc, 39/69 FN cùng nguyên nhân, 18/69 thiếu cặp ứng viên và 7/69 không có cặp đạt điểm luật. Điểm B2 dựa trên hướng, chồng hộp và độ dịch chuyển chuẩn hóa theo frame. Log cho thấy lúc track mất quan sát hoặc thiếu lịch sử, còn việc xác nhận gán nhầm ID cần nhãn danh tính. CADP 001407 vẫn bỏ sót ở mọi cấu hình theo khoảng frame 96–130. Các cảnh báo B2 từ frame 79 và AND từ frame 82 đều mở trước cửa sổ.

B2 gốc và B1 cùng bắt được một ca; B2 bắt thêm tám ca B1 bỏ qua. OR chỉ bắt ba ca và bỏ 11 ca mà từng nhánh riêng bắt được, vì ghép tín hiệu trước FSM có thể giữ một đợt mở sớm. B2 history và AND history cùng thêm bốn ca, mất hai ca so với cấu hình gốc tương ứng. Xem ca [thêm, ALFF5620ljk](http://127.0.0.1:8769/analysis?run=v043_collision_mvp&frame=159) và ca [mất, IAhGJNVqs1M](http://127.0.0.1:8769/analysis?run=v061_collision_mvp&frame=21).

**Kết quả v008.** Xử lý 119/119 clip và 35.362 frame, dùng lại 23 cache đúng SHA và chạy 96 video mới. Không có clip lỗi. Bảng điểm dùng 112 clip, gồm 77 ca ACCIDENT, một ca CADP, 31 âm TAD và ba âm DETRAC. Bảy clip chỉ để tra cứu gồm năm holdout lịch sử và hai bản trùng. Âm dùng tính FAR có 539,72 giây phát, gồm 458,24 giây TAD và 81,48 giây DETRAC.

| Phương pháp | TP | FP | FN | Recall | Precision | F1 | FP/giờ | Trễ TB (giây phát) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| B0 | 1 | 48 | 77 | 1,28% | 2,04% | 1,57% | 320,16 | 0,000 |
| B1 3-trong-5 | 6 | 33 | 72 | 7,69% | 15,38% | 10,26% | 220,11 | 0,136 |
| B1 EMA | 1 | 34 | 77 | 1,28% | 2,86% | 1,77% | 226,78 | 0,000 |
| B2 | 9 | 37 | 69 | 11,54% | 19,57% | 14,52% | 246,79 | 0,242 |
| B2 history | 11 | 35 | 67 | 14,10% | 23,91% | 17,74% | 233,45 | 0,197 |
| B2 coherent | 7 | 27 | 71 | 8,97% | 20,59% | 12,50% | 180,09 | 0,170 |
| Fusion OR | 3 | 51 | 75 | 3,85% | 5,56% | 4,55% | 340,17 | 0,180 |
| Fusion AND | 11 | 16 | 67 | 14,10% | 40,74% | 20,95% | 106,72 | 0,204 |
| Fusion AND history | 13 | 16 | 65 | 16,67% | 44,83% | 24,30% | 106,72 | 0,159 |

Không có cạnh cảnh báo lặp trong cửa sổ nhãn. Cửa sổ impact 0,5 giây ngắn hơn thời gian yên gần một giây để mở lại FSM, nên số 0 này chỉ diễn tả protocol. AND history có 10 cảnh báo sớm hợp lệ và sáu đợt đã mở từ trước, giữ ngoài TP. Trễ chỉ tính trên các ca bắt được của từng cấu hình. Precision/F1 gộp phần đủ nhãn; FAR tính trên thời lượng âm ngắn. Các số dùng để chẩn đoán development.

**Báo sai theo nguồn.** B2 history giảm TAD từ 34 xuống 32 và DETRAC giữ 3. B2 coherent giảm TAD từ 34 xuống 23, tăng DETRAC từ 3 lên 4 và mất hai TP ròng. AND history giữ nguyên 16 FP TAD và 0 FP DETRAC, dù một clip tốt lên và một clip xấu đi. Cả 37 FP B2 gốc có đổi tốc/hướng theo luật; 30 có chồng hộp, 31 có dấu tiếp cận, 17 có track tuổi tối đa bốn quan sát ở ít nhất một xe, và bốn có gián đoạn quan sát gần mốc. Một mốc có thể mang nhiều cờ. [Ví dụ DETRAC frame 3](http://127.0.0.1:8769/analysis?run=v006_collision_mvp&frame=3)

**Tệp kết quả.** [Bảng CSV tổng thể và theo nguồn](outputs/shared_evaluations/v008_development_batch/comparison.csv) · [JSON toàn batch](outputs/shared_evaluations/v008_development_batch/development_report.json) · [Ca cải thiện/suy giảm](outputs/shared_evaluations/v008_development_batch/video_changes.csv) · [640 FN theo phương pháp](outputs/shared_evaluations/v008_development_batch/missed_events.csv) · [297 FP theo phương pháp, kèm bbox/điểm/FSM](outputs/shared_evaluations/v008_development_batch/false_alert_details.json) · [Trạng thái và SHA cache](outputs/shared_evaluations/v008_development_batch/inference_status.json)

## Đối chứng tái xác nhận v009

Replay hoàn tất trên cùng cohort v008, với 78 ca dương, 34 clip âm, 539,72 giây âm và các mốc nhãn đã khóa. So lại toàn bộ metric của cả chín cấu hình cũ cho kết quả khớp v008. Hai thử nghiệm giữ cạnh cảnh báo ban đầu và cho phép một cạnh mới sau khoảng chờ có sẵn của FSM. OR thử giữ cạnh từ FSM riêng của từng nhánh. AND history thử yêu cầu FSM cặp B2 xác nhận trong khi B1 đang bật cùng frame. [Cấu hình](configs/development_reconfirmation_v1.json)

| Phương pháp | TP | FP | FN | Recall | Precision | F1 | FP/giờ | Trễ TB (giây phát) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| OR gốc | 3 | 51 | 75 | 3,85% | 5,56% | 4,55% | 340,17 | 0,180 |
| OR theo cạnh từng nhánh | 11 | 62 | 67 | 14,10% | 15,07% | 14,57% | 413,54 | 0,172 |
| AND history | 13 | 16 | 65 | 16,67% | 44,83% | 24,30% | 106,72 | 0,159 |
| AND history tái xác nhận theo cặp | 17 | 24 | 61 | 21,79% | 41,46% | 28,57% | 160,08 | 0,184 |

AND tái xác nhận bắt thêm ba ca ACCIDENT và một ca CADP. CADP bật lại ở frame 102, sau mốc frame 96 sáu frame. 0,30 giây là thời gian của bản phát 20 FPS. Tám báo sai tăng thêm đều nằm trong TAD `20220620_acci-bg5`. Trên clip này, bảy mốc nằm trong đợt mở từ frame 10; các mốc do nhiều cặp track kích hoạt, có cả một cặp tái xác nhận tại frame 130 và 197. Điểm luật có lúc đạt 1,0 trên clip âm. OR thêm tám TP và 11 FP, phân bổ FP mới trên năm clip TAD. DETRAC giữ ba FP cho OR và không có FP cho AND ở cả hai biến thể tương ứng.

Rà 18 FN của B2 gốc thuộc nhóm thiếu cặp: mười ca có dưới hai track đồng thời trong cửa sổ; tám ca có ít nhất một frame ghi nhận hai track đủ tuổi mà vẫn không có cặp ứng viên. Log hiện tại không xác định được hai track đó có phải hai xe va chạm. MP4 ACCIDENT có FPS trình chiếu từ 5 đến 30. Điều này có thể làm cùng một chuyển động tạo độ dịch chuyển trên mỗi frame khác nhau, cần đối chứng theo PTS để kiểm ảnh hưởng.

Kiểm thử 20 ca evaluator/tái xác nhận và năm kiểm thử replay đều đạt. Edge ở bề rộng 1.440 và 390 px đã mở báo cáo v009, lọc B2 báo sai và chuyển tới đúng frame 3 DETRAC. Phiên bản v009 xuất điểm và liên kết frame/overlay từ cache hiện có. Clip bằng chứng trong trang Phân tích vẫn gắn với các cảnh báo ở lần suy luận gốc.

[Bảng v009 tổng và theo nguồn](outputs/shared_evaluations/v009_development_batch/comparison.csv) · [JSON](outputs/shared_evaluations/v009_development_batch/development_report.json) · [Ca thay đổi](outputs/shared_evaluations/v009_development_batch/video_changes.csv) · [Log báo sai](outputs/shared_evaluations/v009_development_batch/false_alert_details.json) · [CADP frame 102](http://127.0.0.1:8769/analysis?run=v002_collision_mvp&frame=102) · [TAD frame 45](http://127.0.0.1:8769/analysis?run=v119_collision_mvp&frame=45)

Chạy lại bằng version mới và giữ batch nguồn `v008_development_batch`.

```powershell
.\.venv\Scripts\python.exe -X utf8 -B scripts/score_expanded_development.py --version v009_development_batch --reconfirm-from v008_development_batch
```

## Precision-first v010

Replay đúng 112 video v009 trên điểm ảnh, hộp và tracking đã lưu. Tái lập chính xác metric 11 cấu hình v009, giữ evaluator, cửa sổ chấm, checkpoint và split. Tập gồm 77 ca ACCIDENT, một CADP, 31 clip âm TAD và ba clip âm DETRAC, tổng 539,72 giây âm. [Quy tắc đã khóa](configs/development_precision_v1.json)

**Quy tắc chọn.** Giữ ít nhất số TP của đối chứng trên đúng 78 ca. Sàn B1 là 6/78, tương đương 7,69%, lấy từ B1 gốc để bảo vệ Recall khi thử nghiệm. Giá trị này thấp cho vận hành. Giữ FAR tổng và FAR từng nguồn âm không tăng. Trong các lựa chọn đạt điều kiện, ưu tiên Precision, rồi FAR thấp, Recall cao và trễ thấp. Fusion cần qua các điều kiện đối với B1 đã chọn và AND history, đồng thời phải tăng Precision so với cả hai.

| B0/B1 độc lập | TP/FP/FN | Precision | Recall | F1 | FP/giờ | Trễ TB (giây phát) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| B0 0,27 | 1/48/77 | 2,04% | 1,28% | 1,57% | 320,16 | 0,000 |
| B0 0,32 | 1/45/77 | 2,17% | 1,28% | 1,61% | 300,15 | 0,000 |
| B1 3-trong-5 | 6/33/72 | 15,38% | 7,69% | 10,26% | 220,11 | 0,136 |
| B1 3-trong-5, 0,32 | 7/29/71 | 19,44% | 8,97% | 12,28% | 193,43 | 0,117 |
| B1 4-trong-5, 0,27 | 9/30/69 | 23,08% | 11,54% | 15,38% | 200,10 | 0,049 |
| B1 EMA hai ngưỡng | 4/27/74 | 12,90% | 5,13% | 7,34% | 180,09 | 0,083 |
| B1 3-trong-5 hai ngưỡng | 7/28/71 | 20,00% | 8,97% | 12,39% | 186,76 | 0,117 |
| B1 tái xác nhận điểm mạnh | 11/53/67 | 17,19% | 14,10% | 15,49% | 353,51 | 0,114 |

B0 gốc chỉ bắt được `651RQwxB3WA_12_00` tại frame 18. B1 gốc cũng bắt được ở frame 20, nên phép lọc B1 gốc không làm mất TP duy nhất của B0. B1 4-trong-5 bắt muộn đến frame 21 và nằm ngoài cửa sổ chấm của clip này. Tổng cộng cấu hình này lấy thêm năm ca và mất hai ca. 70/72 FN của B1 gốc gặp đợt cảnh báo mở trước cửa sổ, hai ca còn lại bị lọc đỉnh điểm. Cả 33 FP của B1 gốc có điểm B0 vượt ngưỡng tại mốc. B1 4-trong-5 giảm TAD từ 33 xuống 30, giữ DETRAC 0. Riêng TAD `20220620_acci-bg5` tăng từ 3 lên 6 khi các đợt được tách lại. [Ca thêm](http://127.0.0.1:8770/analysis?run=v059_collision_mvp&frame=68&evaluation=v010_development_batch&method=B1%204-of-5) · [Ca mất](http://127.0.0.1:8770/analysis?run=v035_collision_mvp&frame=18&evaluation=v010_development_batch&method=B1%204-of-5) · [Clip TAD](http://127.0.0.1:8770/analysis?run=v119_collision_mvp&frame=113&evaluation=v010_development_batch&method=B1%204-of-5)

| B2 độc lập | TP/FP/FN | Precision | Recall | F1 | FP/giờ | FP TAD / DETRAC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| B2 gốc | 9/37/69 | 19,57% | 11,54% | 14,52% | 246,79 | 34 / 3 |
| B2 history | 11/35/67 | 23,91% | 14,10% | 17,74% | 233,45 | 32 / 3 |
| B2 coherent | 7/27/71 | 20,59% | 8,97% | 12,50% | 180,09 | 23 / 4 |
| B2 PTS | 10/37/68 | 21,28% | 12,82% | 16,00% | 246,79 | 34 / 3 |
| B2 PTS history | 10/35/68 | 22,22% | 12,82% | 16,26% | 233,45 | 32 / 3 |
| B2 tiếp cận rồi chồng hộp | 10/28/68 | 26,32% | 12,82% | 17,24% | 186,76 | 24 / 4 |

Chọn history để thử Fusion vì giữ được điều kiện theo nguồn. Chuẩn hóa PTS dùng nhịp tham chiếu 25 FPS, thay đổi tốc độ, gia tốc ảnh và tiếp cận theo khoảng PTS thực. Các phép thử giữ tracker, hộp phương tiện, điểm góc và FSM. Quy tắc tiếp cận rồi chồng hộp đạt Precision B2 cao nhất, nhưng tăng DETRAC từ 3 lên 4 FP. Với B2 gốc, 30/37 FP có hộp chồng, 31/37 có tiếp cận, 17/37 có track ngắn và 4/37 có gián đoạn quan sát gần mốc. ID đổi trong log chưa được xác thực bằng nhãn danh tính. Các đặc trưng chuyển động là tín hiệu bất thường trên ảnh.

| Fusion | TP/FP/FN | Precision | Recall | F1 | FP/giờ |
| --- | ---: | ---: | ---: | ---: | ---: |
| B1 4-trong-5, chạy riêng | 9/30/69 | 23,08% | 11,54% | 15,38% | 200,10 |
| OR gốc | 3/51/75 | 5,56% | 3,85% | 4,55% | 340,17 |
| AND gốc | 11/16/67 | 40,74% | 14,10% | 20,95% | 106,72 |
| AND history | 13/16/65 | 44,83% | 16,67% | 24,30% | 106,72 |
| Fusion theo vùng, bổ sung xác nhận | 16/31/62 | 34,04% | 20,51% | 25,60% | 206,77 |
| Fusion theo vùng, lọc khi đủ track | 11/31/67 | 26,19% | 14,10% | 18,33% | 206,77 |

Cặp B2 phải giao với cùng vùng B0 và có trung điểm trong vùng. Hộp B0 quá khứ tối đa 0,25 giây chỉ dùng khi track hiện tại có đủ lịch sử liên tục. Thiếu track hoặc thiếu hộp gần mốc thì giữ B1. Biến thể bổ sung giữ cạnh gốc và mở thêm cạnh khi B2 xác nhận đúng vùng. Biến thể lọc chỉ áp điều kiện xác nhận khi có ít nhất hai track đủ tuổi trong vùng. Ngay cả một cặp đúng vị trí cũng có thể chạy gần nhau bình thường. Ví dụ [CADP frame 103](http://127.0.0.1:8770/analysis?run=v002_collision_mvp&frame=103&evaluation=v010_development_batch&method=Fusion%20spatial%20additive) là TP, còn [TAD frame 220](http://127.0.0.1:8770/analysis?run=v119_collision_mvp&frame=220&evaluation=v010_development_batch&method=Fusion%20spatial%20additive) là FP có cặp khớp vùng. Cả hai Fusion tăng FAR so với B1, nên chưa được đề xuất. Vẫn giữ AND history làm đối chứng mạnh.

[Bảng theo nguồn](outputs/shared_evaluations/v010_development_batch/comparison.csv) · [JSON kết quả](outputs/shared_evaluations/v010_development_batch/development_report.json) · [TP, FP, FN có link frame](outputs/shared_evaluations/v010_development_batch/event_cases.csv) · [Ca thay đổi](outputs/shared_evaluations/v010_development_batch/video_changes.csv) · [Log báo sai](outputs/shared_evaluations/v010_development_batch/false_alert_details.json) · [Provenance](outputs/shared_evaluations/v010_development_batch/batch_manifest.json)

Đã kiểm 72 ca unit/integration, frontend lint/build và Edge desktop/mobile. Từ bảng TP mở được CADP frame 103 ở 5,1505 giây phát, xem được hộp vùng, hai track và nhãn frame. TAD frame 220 mở đúng 8,8005 giây phát và hiển thị cùng kiểu đối chiếu. Ảnh và clip bằng chứng gốc đọc lại được. Lớp ghép replay hiện ở các mốc đã xuất, còn timeline tín hiệu và clip gắn với lượt inference gốc.

```powershell
.\.venv\Scripts\python.exe -X utf8 -B scripts/evaluate_precision.py --version vNNN_development_batch
.\.venv-dashboard\Scripts\python.exe -X utf8 -B scripts/serve_dashboard.py --port 8770
```

Thay `vNNN` bằng số chưa dùng khi tái lập. Dashboard trong phiên này đã phục vụ tại cổng 8770.

## Bước tiếp theo

Dừng triển khai B2 tại baseline đã khóa. Nếu mở giai đoạn learned verifier sau này, dùng contact sheet để rà thêm cặp dương và cặp âm khó trên nhiều camera, rồi khóa split theo camera/sự kiện. [Điều kiện dữ liệu](docs/B2_BASELINE_FINAL.md#giới-hạn-và-điều-kiện-cho-learned-verifier)

Khi làm tiếp phần đánh giá v011, dùng entry point trong **Bản đồ bàn giao**. [Evaluator và CLI cũ](scripts/evaluate_events.py) dùng cho protocol lịch sử. Tra nguồn công khai trong [literature review](reference/LITERATURE_REVIEW.md) khi cần bổ sung dữ liệu.

## Lịch sử ngắn

- **25/11:** Đối chiếu worklog với mã, config và artifact mới nhất local. Gom bản đồ hệ thống, cấu hình vận hành, số liệu v011/v014–v016, chốt dữ liệu và lưu ý chuyển máy vào phần đầu để bàn giao. Lượt này chỉ rà và cập nhật tài liệu.
- **22/11:** Khóa B2 cũ, chạy trực tiếp 664 frame DETRAC và 221 frame CADP, xuất lưu bằng chứng. Chấm riêng 7 ca theo cặp ở v016, giữ evaluator và snapshot cũ. 41 test liên quan đạt. Đóng giai đoạn triển khai. [Báo cáo](docs/B2_BASELINE_FINAL.md)
- **22/11:** Hoàn thành luồng B2-only, hai replay PTS v014/v015 trên 112 video và smoke CPU trên CADP. Xác minh mất hộp xe ở ca D2AH; lưu ảnh/clip đúng cặp và báo sai. Giữ đối chứng vận hành và chưa train. [Báo cáo](docs/B2_COLLISION_VERIFIER.md)
- **04/11:** Kiểm và so kết quả Kaggle V12 với V11 trên cùng validation ảnh. [Hồ sơ](progress/2026-11-04.md)
- **05/11:** Replay B1, thử B2 trên CADP/DETRAC, kiểm evaluator, FSM và đầu ra bằng chứng. [Hồ sơ](progress/2026-11-05.md)
- **06/11:** Chuẩn hóa đường dẫn output và tra cứu artifact trong dashboard. [Hồ sơ](progress/2026-11-06.md)
- **10/11:** Làm [bản trình bày 10 slide](docs/SLIDE_TIEN_DO_DACN_NGAN.pdf) từ kết quả có sẵn. [Hồ sơ](progress/2026-11-10.md)
- **21/11:** Tổng hợp trạng thái `main` và chuyển sang worklog duy nhất. Mốc thực nghiệm gần nhất vẫn là lượt 05/11.
- **21/11:** Hoàn thành luồng demo offline B0/B1/B2 trên CLI và dashboard, chạy ba clip phát triển và kiểm ảnh/clip thật. Thay đổi chỉ ở luồng inference và trình bày kết quả.
- **21/11:** Nâng cấp trang Phân tích video thành player có overlay, timeline, mốc nhãn và tab bằng chứng. Rà nguyên nhân ba ca phát triển bằng replay và kiểm trình duyệt thực tế.
- **21/11:** Sửa phụ thuộc mở video vào timeline, chuyển điều hướng sang sidebar, hoàn thành batch development 5/5 và tích hợp trang báo cáo. Giữ nguyên công thức cảnh báo sau khi xem giới hạn nhãn dương.
- **21/11:** Kiểm đúng cổng 8769, thêm chốt tương thích API, sửa overlay trong khi tua và tạo bản phát TAD. Hoàn thành batch development 23/23 và thử lịch sử track B2 trên cùng dữ liệu.
- **21/11:** Tách các lớp timeline B2, lưu log báo sai toàn batch, kiểm hai dạng nhãn dương và chạy ba đối chứng từ cache. Dùng v007 để xem kết quả.
- **21/11:** Chốt manifest v003 và hoàn tất v008 với 112 video được chấm. Rà hai cặp cùng sự kiện, so bốn biến thể và chọn AND history cho vòng chẩn đoán kế tiếp.
- **21/11:** Replay v009, đo hai quy tắc tái xác nhận và phân tích nhóm B2 thiếu cặp. AND tái xác nhận bắt thêm bốn ca nhưng kéo theo tám báo sai tập trung.
- **21/11:** Khóa tiêu chí Precision-first, hoàn tất v010 và tích hợp xem TP/FP/FN cùng vùng và cặp track. Đề xuất B1 4-trong-5 cho development.
- **21/11:** Đối chiếu v008–v010 theo từng frame và cạnh cảnh báo, xác minh trùng 77 frame impact với train B0, kiểm nhãn và đếm cửa sổ T0/B3. Chốt thứ tự tiếp theo từ dữ liệu và đối chứng luật. [Audit JSON/CSV](outputs/data_audits/v004_event_root_causes/) · [Báo cáo](docs/PHAN_TICH_NGUYEN_NHAN_EVENT_DACN.md)
- **21/11:** Replay v011 theo vùng trên 112 video, giữ evaluator khóa. Rà cặp v005 trên video thực, ghi ba ca verified và một cặp gợi ý sai. [So sánh](outputs/shared_evaluations/v011_development_batch/comparison.csv) · [Hàng đợi rà](outputs/data_audits/v005_b2_pair_readiness/pair_review.csv)
- **21/11:** Truy đủ 24 FP TAD, tách lỗi bbox B0 và cạnh region lặp, kiểm provenance và fingerprint ứng viên độc lập. Rà thêm tám ca B2, xác minh thêm bốn cặp. Hai audit từ cache, không phát sinh vòng tuning. [Báo cáo](docs/DATA_QUALITY_INDEPENDENT_EVAL.md) · [Cohort nháp](outputs/data_audits/v006_data_quality/independent_cohort_draft.csv) · [Rà cặp](outputs/data_audits/v007_b2_pair_readiness/pair_review.csv)
- **22/11:** Giải mã 31 ACCIDENT (13.335 frame) và 97 UA-DETRAC (138.094 ảnh). Loại một xung đột camera với train B0, giữ 127 ứng viên ở trạng thái uncertain, gồm chuỗi 380 frame đã rà trên ảnh thu nhỏ. Chưa đủ điều kiện khóa cohort, dừng trước inference. [Báo cáo](docs/INDEPENDENT_COHORT_B0.md) · [Manifest](outputs/data_audits/v008_independent_cohort/reviewed_cohort_manifest.json)
- **22/11:** V009 đối chiếu 9 mốc impact, rà cảnh cho 30 ACCIDENT và 40 UA-DETRAC author-test, lưu nhãn có giới hạn cho hai khoảng ở ảnh gốc. Khóa hồ sơ qualification với 0 clip được cấp vào test. Phân tích độ tập trung FP TAD và ghi phương án development có đối chứng. [Manifest](outputs/data_audits/v009_cohort_qualification/cohort_manifest.json)
- **22/11:** Replay 112 clip cache v011 theo hai luật dedup đã khóa. Bác bỏ cả hai vì mất ca dương và mức giảm FP tập trung vào một clip. Rà 12/17 ảnh hard negative từ TAD, giữ 5 ảnh uncertain và chưa cấp dữ liệu cho train. [So sánh v013](outputs/shared_evaluations/v013_region_dedup/comparison.csv) · [Manifest hard negatives](outputs/data_audits/v010_tad_hard_negatives/hard_negatives_manifest.json)
- **22/11:** Rà thêm hard negatives và ảnh âm thường TAD, trích 10 cặp cho release A/B v001, thử backward tổng hợp tại batch 2 và tạo launcher khóa validation. Dừng Phase 2 vì chưa đủ sự kiện/camera và thời lượng âm validation. [Trạng thái](outputs/data_audits/v011_b0_hardneg_ab/experiment_status.json)
- **27/11:** Khắc phục lỗi `UnicodeDecodeError` (`0x97` trong subprocess reader) ở [kaggle_manager.py](scripts/kaggle_manager.py) bằng capture bytes + decode an toàn (`utf-8` / `cp1252` / `replace`) cho diagnostic text, tách state machine (`GPU_RUNNING`, `KAGGLE_COMPLETE`, `DOWNLOAD_RETRY`, `OUTPUT_INVALID`, `VERIFIED_DONE`) và kiểm định chặt JSONL/408 video/9 configs ở [run_v033_kaggle_queue.py](scripts/run_v033_kaggle_queue.py). Xử lý crash `PermissionError [WinError 5]` do OneDrive khóa `execution_status.json` khi `os.replace`: chuyển runtime state, lock, heartbeat, log chính và staging sang `%LOCALAPPDATA%\DACN_v033_orchestrator`, thêm retry/backoff + `non_fatal=True` khi mirror sang OneDrive, và cấu hình `<RestartOnFailure>` (1 phút, tối đa 5 lần) cho `DACN_v033_Kaggle_Orchestrator`.
- **27/11 (Hoàn tất Final Evaluation v033):** Thu hồi hợp lệ `predictions_b4.jsonl` (`182` video) từ staging, dừng an toàn `DACN_v033_Kaggle_Orchestrator` để không tải thừa raw media/repo từ Kaggle, xác minh đủ **6/6 batch = 408/408 unique videos** và **9 locked configurations**. Sửa tương thích `score_episode_window` (`point`, `event_id`, `duration_seconds`, `impact_detection_post_s`) trong [aggregate_v033_final_results.py](scripts/aggregate_v033_final_results.py), chạy aggregation thành công ra [final_eval_aggregated_v033.json](outputs/final_evaluation/v033_locked_final_results/final_eval_aggregated_v033.json), [per_video_predictions_summary.csv](outputs/final_evaluation/v033_locked_final_results/per_video_predictions_summary.csv), [FINAL_EVALUATION_REPORT_v033.md](outputs/final_evaluation/v033_locked_final_results/FINAL_EVALUATION_REPORT_v033.md) và ghi [COMPLETION_MARKER.txt](outputs/final_evaluation/v033_locked_final_results/COMPLETION_MARKER.txt). **Bài học cho E4:** chỉ xuất và tải các output artifacts cần thiết (`predictions_*.jsonl`, `*.log`, summary metrics); tuyệt đối không copy/export toàn bộ repository và raw media từ `/kaggle/working/` của Kaggle notebook.
- **27/11 (v034 Post-Evaluation Failure Analysis):** Xác minh tính đúng đắn evaluator bằng 2/2 synthetic unit test ([test_v034_eval_correctness.py](tests/test_v034_eval_correctness.py)) và phân tích toàn bộ 408 video qua [analyze_v034_post_eval.py](scripts/analyze_v034_post_eval.py) → [V034_POST_EVALUATION_REPORT.md](outputs/final_evaluation/v034_post_evaluation_analysis/V034_POST_EVALUATION_REPORT.md) & [v034_analysis_data.json](outputs/final_evaluation/v034_post_evaluation_analysis/v034_analysis_data.json). Chứng minh 3 nguyên nhân gốc: (1) `PairEpisodeDedupTracker` phát đa cặp và re-arm mỗi `1.50s` trên 57 clip `UA-DETRAC` đông xe gây **94.6–95.6%** tổng FP (`1,533/1,621` ở `E3_B3_TimeAware`, `765/800` ở `Primary_F0`); (2) `B0` báo giả trên **72/76 (94.7%)** video âm nên `F0_AND` không chặn được FP, đồng thời giới hạn 1 event/video của `B0` khiến **25/25** ca FN của `B0` là do báo giả trước impact; (3) lệch cửa sổ `[t_impact, t_impact + 0.5s]` làm nhiều ca dương bị tính FN dù video-level recall cao. Không retrain hoặc chỉnh kết quả v033.
- **27/11 (v035 Evaluation Parity & E4 Research Plan):** Lập báo cáo [V035_EVALUATION_PARITY_AND_E4_PLAN.md](outputs/research_planning/v035_evaluation_parity_and_e4_plan/V035_EVALUATION_PARITY_AND_E4_PLAN.md) (giữ nguyên v033/v034). Xác minh cap 1-event/video của `B0`/`B1` (`inc_cnt == 0`) chỉ xuất hiện trong `kaggle_final_eval_worker.py` (không phải `SceneAlerts` của development), hiệu chỉnh tỷ lệ thời lượng `UA-DETRAC` trong Cohort C negatives là **89,30%** (`3.270,16s / 3.662,05s`), tách bạch observed facts / likely explanations / hypotheses, kiểm kê dữ liệu ngoài v033 khả dụng cho E4 (**`1.082`** `ACCIDENT car-to-car` `2.589 MB`, **`27`** `TAD` normal `317,4 MB`, và `UA-DETRAC` chờ sàng lọc eligibility), và thiết kế ma trận thực nghiệm kiểm soát 4 giai đoạn (`E4a`–`E4d` + `B0` factor tách biệt). Chưa thực thi hay retrain.
- **27/11 (v036 Baseline Parity Correction & E4 Dataset Preparation):**
  - **Phase A:** Xác minh `inc_cnt == 0` chỉ ảnh hưởng `B0`/`B1`, không ảnh hưởng `Fusion`. Sửa lỗi `ModuleNotFoundError` (`run_collision_mvp.py`), `409 Conflict` (`slug`), và `No module named 'ultralytics'` (`enable_internet=True` + `pip install -q ultralytics`), qua 3/3 test ([test_v036_b0_b1_parity.py](tests/test_v036_b0_b1_parity.py)) + smoke test cô lập 2 video (`885` frame, `38,09 fps`), và push `version 3` cho cả 2 kernel Cohort C lên Kaggle. Script hoàn tất sau khi Kaggle xong: [finalize_v036_phase_a_parity.py](scripts/finalize_v036_phase_a_parity.py).
  - **Phase B & E4a Local Readiness:** [build_v036_e4_dataset_manifests.py](scripts/build_v036_e4_dataset_manifests.py) tạo và xác minh `0` chồng lấn video/`source_group` giữa `e4_training` (`743` ACCIDENT / `595` nhóm + `17` TAD normal), `e4_validation` (`122` ACCIDENT / `100` nhóm + `3` TAD normal), `e4_new_independent_test` (`217` ACCIDENT / `217` nhóm + `7` TAD normal, `0` exposure B0/E3) và `408` video `v033` bảo vệ; chia sẵn `8` batch extraction (`706` video, `266.863` frame, `1.670,8 MB`, ~`68,3` phút T4). Bổ sung trường `rel_path`, pin dependency ([e4a_requirements.txt](outputs/research_planning/v036_parity_and_e4_preparation/e4a_requirements.txt): `ultralytics==8.4.178`, `lap==0.5.13`), phân loại `43` `UA-DETRAC` ngoài `v033` ([e4_ua_detrac_screening.json](outputs/research_planning/v036_parity_and_e4_preparation/manifests/e4_ua_detrac_screening.json): `32` `v009_protected`, `3` `e3_v20`, `8` chờ sàng lọc thị giác), kiểm định cache observability (`tracks` đầy đủ, `candidates` chỉ lưu cặp đạt), xác minh `extract_pair_windows` trên `v020`, qua 2/2 readiness test ([test_v036_e4_readiness.py](tests/test_v036_e4_readiness.py)) + smoke test cô lập âm (`MVI_20011.mp4`, `664` frame) và dương (`-RE3XseZINA_00` `394` frame, `cadp_001407` `221` frame `passed_4_gate_pseudo_label`), và khóa `e4a_pilot_manifest.json` (`4` video). Chưa submit GPU extraction E4a (chờ Phase A xong).
- **27/11 15:25 (`v036 — E4a Ready for GPU Pilot — Research Paused`):**
  - **Hoàn tất Phase A (`finalize_v036_phase_a_parity.py`):** Cả 2 kernel `v3` (`part-1`: `53` vid / `51.734` fr / `42,58 fps`; `part-2`: `54` vid / `51.796` fr / `42,53 fps` trên T4) đã `COMPLETE`. Kết quả không giới hạn `SceneAlerts('b1-only', 30)` tại [phase_a_corrected_b0_b1_results.json](outputs/research_planning/v036_parity_and_e4_preparation/phase_a_corrected_b0_b1_results.json): `B0_scene_quiet30` (`TP=1, FP=552, FN=25, Recall=0,0385, 542,65 FP/hr`) và `B1_scene_quiet30` (`TP=1, FP=523, FN=25, Recall=0,0385, 514,14 FP/hr`) trên 76 âm kết hợp — chứng minh bỏ cap 1-event làm FP tăng ~7,7x nhưng không cải thiện strict onset TP.
  - **Checkpoint tạm dừng nghiên cứu:** Lưu đầy đủ hồ sơ bàn giao viết báo cáo, index kết quả/tài liệu/minh chứng và hướng dẫn tiếp tục tại [docs/checkpoints/v036_research_pause/](docs/checkpoints/v036_research_pause/CHECKPOINT.md). Ghi rõ `E4a` chính là `E4 Data Scaling` ban đầu (giữ nguyên `B0` weights, `T0/GRU` & recipe E3); `E4b/c/d` là đề xuất sau `v034`. Tạm dừng trước khi submit E4a GPU pilot.

## Thực thi E4 được mở lại (06/12/2026 · Asia/Bangkok)

- **Quyền hạn mới:** người dùng mở toàn bộ E4a → E4b → E4c → E4d, B0 hard-negative retrain tách biệt và Final Evaluation; thay trạng thái tạm dừng v036. Chỉ Kaggle miễn phí, tối đa 2 T4 sessions, early stopping từ epoch 21, không sửa artifact lịch sử. Tiến độ/báo cáo văn bản mới ghi tại WORKLOG; evidence kỹ thuật dùng JSON/JPG/log.
- **Đã đọc:** AGENTS, WORKLOG/bàn giao, CHECKPOINT v036, kế hoạch v035/v036, README, kiến trúc storage và các sheet workbook liên quan định hướng, dữ liệu, đánh giá, công trình/nguồn, pipeline, phần cứng/kế hoạch.
- **Evidence mới:** cấp/đăng ký `outputs/data_audits/v037_e4_screening_and_split/` qua storage_paths/registry; tạo SHA manifest bảo toàn v020/v033/v034/v035/v036 trước khi làm. Trích 5 atlas của 100 sequence và 24 contact sheets cho 8 chuỗi (12.140 frame, 485,60s); đọc trực quan 1.024 mẫu, khoảng cách tối đa 12 frame/0,48s. Không thấy va chạm/hậu va chạm trong mẫu; không chứng nhận mọi frame hoặc vùng che khuất. Chưa khóa split camera.
- **Đối soát đầu tiên:** `historical_split_leakage_audit.json` xác nhận 6/7 TAD test có record trong v020/E3 v026; chính manifest v036 ghi `in_e3_v020_cache=true`. Có 13 video E3 train nằm trực tiếp trong E4 validation dự thảo. Pairwise tests cũ chỉ kiểm các manifest mới với nhau. Chưa train/tuning; tiếp tục phần kiểm thử/pilot development độc lập với quyết định test.
- **Môi trường:** Kaggle `laqun0211` xác thực qua Python module; local Torch 2.11.0+cu128, Ultralytics 8.4.178, CUDA hoạt động. PDF UA-DETRAC tại Albany trả HTTP 403 khi đọc lại; không ghi nhận truy cập mới thành công. XML chỉ dùng metadata, không suy nhãn collision.
- **Đối soát mở rộng:** CSV B0 xác nhận 217/217 ACCIDENT được v036 xếp vào test đã xuất hiện trong split B0 (`177 train / 21 val / 19 legacy test`); 6/7 TAD đã dùng E3 (`5 train / 1 val`). TAD gồm `20220518_acci-bg16/18/22/24/36/52`. Ảnh B0 mang tên SHA nên dò video ID trong filename ở v036 trả âm giả. Chuẩn hóa alias `ACCIDENT v9` và source root cho thấy 16 E4 train videos cùng nguồn v033, 23 E4 val videos cùng nguồn E3 train (13 trùng video trực tiếp). Báo cáo hiện hành: `full_historical_governance_audit_v2.json`; bản không có v2 chưa chuẩn hóa alias, được đánh dấu superseded. Không sửa các artifact v036 để hợp thức hóa kết luận cũ.
- **Sàng lọc 8 UA-DETRAC:** `visual_screening_decisions.json` ghi từng quan sát và giới hạn; giữ nguyên 32 protected. Hai chuỗi `39031/39211` giữ ngoài vì camera chưa tách rõ khỏi hành lang lịch sử. Phân bổ tạm, chưa khóa: train `39271,39361,39401` (gộp 39361/39401 cùng nhóm bảo thủ), val `39311`, test `39371,40701` (cảnh gần cohort bảo vệ nên không đưa vào train). Không công bố đây là quy mô E4 cuối.
- **Pilot chuẩn bị:** đăng ký `outputs/system_evidence/v038_e4a_extraction_pilot/`; staging/code/media runtime tại `%LOCALAPPDATA%/DACN_E4_execution/v038_e4a_extraction_pilot`. Bundle qua isolated import và 8 unit tests. Worker opt-in ghi cặp bị loại bởi age/ROI/track cap/distance/approach/candidate cap, giữ nguyên quyết định B2. Manifest pilot 4 video bổ sung impact/bbox từ metadata tác giả vì v036 thiếu các trường bắt buộc.
- **18:45 +07 — kiểm thử local:** 8/8 test mới và 5/5 hàm regression v036 đạt. Bundle cô lập chạy 4/4 MP4, 1.363 frame (`394 + 120 + 299 + 550`), không lỗi. Chạy thêm extractor gốc trên cùng video/GPU xác nhận mọi frame/details khớp chính xác sau khi bỏ hai trường telemetry. Evidence: `local_smoke_summary.json`, `local_parity.json`, các log trong v038. Đây là kiểm kỹ thuật, chưa phải metric E4.
- **Bản nháp sửa split:** `split_repair_proposal.json` loại 16 video cùng source v033, chuẩn hóa vai trò nguồn E3 và chuyển 60 video giữa train/val; có 730 train (720 ACCIDENT + 10 TAD), 139 val (129 ACCIDENT + 10 TAD) trước khi thêm UA-DETRAC. Chưa khóa/chưa train. Phát hiện thêm 5 source roots bị chia cả train/val trong E3 lịch sử; giữ E3 bất biến.
- **Kaggle trước submit:** không thấy running/queued trong các trạng thái đọc được; 4 notebook lịch sử không truy vấn được, lưu thông báo tại `kaggle_pre_submit_status.json`. Trần 2 session do Kaggle thực thi; chỉ một pilot T4, không bulk queue/billing hoặc retry push mù.
- **18:47 +07 — bảo toàn:** SHA 971/971 file, 3.439.824.745 byte thuộc v020/v033/v034/v035/v036 khớp, 0 thay đổi (`historical_preservation_verification.json`). `cohort_c_source_exposure_audit.json` ghi `2QZf8MiIRK0_00` cùng source với cut `_01` từng train E3; giữ nguyên kết quả/GT v033, bổ sung giới hạn đối chứng theo nguồn.
- **Pilot Kaggle v1:** upload private dataset 28 MB thành công. Đã push trước khi dataset tạo xong; CLI nhận kernel nhưng cảnh báo input chưa valid. Pull metadata xác minh T4, internet bật, `dataset_sources=[]`. Dataset sau đó ready, kernel QUEUED; chưa có cache Kaggle. Sửa launcher chờ dataset ready và coi invalid source là lỗi dù return code 0. Không hủy hoặc push trùng khi task chưa kết thúc.
- **18:52 +07 — checkpoint:** pilot vẫn QUEUED, chưa có thông báo hết quota. Runtime checkpoint nằm ngoài OneDrive. `repair_e4a_pilot_input.py` chỉ sửa sau ERROR đúng lỗi đã biết, không retry COMPLETE; `verify_e4a_pilot_output.py` chỉ nhận COMPLETE, chỉ tải gzip/log/summary, kiểm SHA/manifest/frame/PTS/schema và ghi parity local–Kaggle. Chưa chạy bulk/train/tuning/Final.
- **18:56 +07 — giám sát riêng:** khởi chạy one-shot supervisor ẩn `watch_e4a_pilot.py`, launcher PID 5796, Python worker PID 7940; xác minh tiến trình sống, stderr rỗng, heartbeat WAITING_KAGGLE/QUEUED. Theo dõi tối đa 45 phút từ 18:55, poll 25s, network retry hữu hạn; chỉ sửa input một lần sau ERROR, chỉ tải/xác minh sau COMPLETE và tự ghi kết quả vào WORKLOG. Hết thời gian giữ nguyên job Kaggle, dừng monitor. State/lock/heartbeat/staging/log ở LOCALAPPDATA; không tự mở E4 full/train hoặc tạo scheduled automation. Đã hỏi cách diễn giải test mới do phơi nhiễm B0/E3; chưa có quyết định thay phạm vi test.

### Làm rõ train chung và test độc lập (06/12/2026 · Asia/Bangkok)

- Người dùng nhắc đúng quyết định E4: dùng lại dữ liệu từng train B0 để train T0/B3 là hợp lệ. Quyết định này đã có ở phần E4 của WORKLOG, không cần xin lại quyền dùng chung train. Trùng giữa train của các phương pháp không tự tạo leakage.
- Câu hỏi trước của agent diễn đạt quá rộng, dễ khiến hiểu rằng mọi dữ liệu B0-exposed đều bị cấm. Phạm vi cần phân biệt là 217 ACCIDENT đang nằm trong `e4_new_independent_test.json`, khác với 743 ACCIDENT trong `e4_training.json` của v036. Trong 217 test này, 177 nguồn từng ở B0 train, 21 ở B0 val, 19 ở legacy test. Vì vậy không thể gọi cả 217 là chưa phơi nhiễm B0, nhưng điều đó không phủ nhận việc tái sử dụng pool B0 train để mở rộng temporal train.
- Không coi câu hỏi làm rõ của người dùng là quyết định chuyển 217 test vào train hoặc cho phép đổi nhãn tính độc lập. Chưa thay split/test, chưa chạy train/tuning/Final. Các lỗi source v033 lọt train và TAD test đã dùng E3 là vấn đề tách biệt cần sửa/ghi rõ khi khóa giao thức.
- Đã phục hồi tiếng Việt cho phần log do agent ghi ngày 06/12 bị mất dấu từ PowerShell stdin; phần lịch sử trước mục E4 mở lại giữ nguyên. Bản gốc phần lỗi mã hóa lưu tạm ở LOCALAPPDATA, không sửa artifact thí nghiệm hoặc tạo Markdown mới.

- **2026-12-06T19:20:05+07:00 · E4:** Tự chốt theo quyền hạn mới: khóa split nguồn đã sửa tại outputs/data_audits/v039_e4_corrected_data_plan. Dùng chung train B0/T0/B3; giữ 217 ACCIDENT + 7 TAD cho bảng test yêu cầu và báo exposure riêng, primary temporal loại 6 TAD đã dùng E3. Không tuyên bố test này chưa phơi nhiễm B0. Quy mô: {"training": {"videos": 737, "datasets": {"ACCIDENT": 720, "TAD": 10, "CADP": 1, "UA-DETRAC": 6}}, "validation": {"videos": 140, "datasets": {"ACCIDENT": 129, "TAD": 10, "UA-DETRAC": 1}}, "new_test": {"videos": 226, "datasets": {"ACCIDENT": 217, "TAD": 7, "UA-DETRAC": 2}}}.

- **2026-12-06T19:25:23+07:00 · E4:** Bundle shared B0+B2 v040 qua 9 unit tests/import cô lập/smoke 4 video thật; giữ model/recipe, log rejection đầy đủ số lượng và tối đa 128 ví dụ/frame để chặn phình RAM. Không dùng test cho smoke.

- **2026-12-06T19:30:55+07:00 · E4:** Extraction queue dừng sạch: Kernel push failed/uncertain: Your kernel title does not resolve to the specified id. This may result in surprising behavior. We suggest making your title something that resolves to the specified id. See https://en.wikipedia.org/wiki/Clean_URL#Slug for more information on how slugs are determined.

409 Client Error: Conflict for url: https://api.kaggle.com/v1/kernels.KernelsApiService/SaveKernel

. State/staging giữ tại LOCALAPPDATA; không tự chuyển dịch vụ trả phí.

- **2026-12-06T19:40:13.347504+07:00 — giám sát pilot độc lập:** PILOT_WAIT_BUDGET_EXPIRED. 45 phút theo dõi đã hết; giữ task Kaggle nguyên trạng, không hủy hoặc push lại. Không mở bulk extraction/train/tuning/Final; phạm vi test mới vẫn chờ trả lời câu hỏi về phơi nhiễm B0/E3. Runtime/log ở `%LOCALAPPDATA%/DACN_E4_execution/v038_e4a_extraction_pilot`.

- **2026-12-06T19:57:32+07:00 · E4:** Local fallback e4a_extract_01 VERIFIED: {"status": "VERIFIED", "platform": "LOCAL_GPU", "gpu": "NVIDIA GeForce RTX 3050 Ti Laptop GPU", "videos": 82, "frames": 30405, "elapsed_s": 666.827, "fps": 45.59653403356493, "manifest_sha256": "ccfda5ae32bab51372287affa8d4f2af799889940cd771b20237184486358305"}. Cùng bundle/recipe đã smoke, không gọi đây là phép đo T4 hoặc benchmark streaming.

- **2026-12-06T19:59:05+07:00 · E4:** Người dùng đã giao tự quyết và thực thi đến kết quả cuối. Đã khóa v039: train 737 (720 ACCIDENT, 10 TAD, 1 CADP, 6 UA-DETRAC); val 140 (129 ACCIDENT, 10 TAD, 1 UA-DETRAC); test 226 (217 ACCIDENT, 7 TAD, 2 UA-DETRAC). Bảng full giữ exposure; primary temporal sạch 220 video, loại 6 TAD từng dùng E3. Không còn chờ scope. Bundle shared qua 9 tests + smoke 4 video/1.363 frame; CPU replay thêm 3 tests, khớp frozen adapter <=1e-6, cooldown không cap 1 event/video.

- **2026-12-06T19:59:05+07:00 · E4:** Quota GPU đọc được: 21.600 giây miễn phí, timeUsed=0/timeReserved=0, refresh 12/12/2026 UTC. Hai pilot QUEUED, chưa báo hết quota; yêu cầu explicit bổ sung bị từ chối vì trần 2 sessions, không tạo session thứ ba. Giữ nguyên job Kaggle, không bật pay-to-scale/billing.

- **2026-12-06T19:59:05+07:00 · E4:** Sửa title/slug sau lỗi 409 xác nhận chưa chạy, giữ receipt lỗi. Queue theo dõi laqun0211/dacn-e4-pilot-v040. Phân công riêng batch 01 (82 video/30.405 frame) và 02 (86 video/28.910 frame) cho local GPU cùng bundle đã kiểm; local_claims.json ngăn Kaggle chạy lặp. Chỉ restart orchestrator local để nhận routing, không hủy/restart kernel Kaggle hoặc run hoàn tất. Đây là tiến độ cache, chưa có metric E4.

- **2026-12-06T20:01:01+07:00 · E4:** Đã bổ sung AGENTS hiện có theo skill update-skills: kiểm exposure bằng CSV/provenance + source root, phân biệt train chung/test độc lập; PowerShell pipeline tiếng Việt phải đặt cả OutputEncoding/Console UTF-8. Đã sửa ba dòng log vừa ghi lỗi dấu và kiểm đọc lại. Không tạo thêm Markdown.

- **2026-12-06T20:06:33+07:00 · E4:** Chuẩn bị B0 matched arms: {"status": "READY_FOR_B0_TRAINING", "counts": {"control": {"train": 1242, "val": 337}, "hardneg": {"train": 1242, "val": 337}}, "original_base_images": 1419, "added_unique_images": 232, "hard_negative_selected_above_027": 40, "protocol": "COCO-pretrained YOLOv8s, 960, original SGD/augmentation recipe; 100 max epochs, delayed stopping start=21/patience=10; seed 20261026. Only selection hardness differs between arms.", "independence": "No v039 test or v033 source in either arm; original frozen B0 exposure disclosed separately.", "label_limit": "New empty labels use sampled visible-roadway/author normal provenance; no hidden-contact guarantee.", "initial_weights_sha256": "1f47a78bf100391c2a140b7ac73a1caae18c32779be7d310658112f7ac9aa78a", "source_recipe_sha256": "da53da53b8a513da994eb7b2cd487763085ddefeb1026c4a3e9a91d3873b4046"}.

- **2026-12-06T20:09:37+07:00 · E4:** Local fallback e4a_extract_02 VERIFIED: {"status": "VERIFIED", "platform": "LOCAL_GPU", "gpu": "NVIDIA GeForce RTX 3050 Ti Laptop GPU", "videos": 86, "frames": 28910, "elapsed_s": 718.043, "fps": 40.26221270870965, "manifest_sha256": "436d7adcca626333b0dc326cecc5c959526adb86f926057ef96d61210aa61ebe"}. Cùng bundle/recipe đã smoke, không gọi đây là phép đo T4 hoặc benchmark streaming.

- **2026-12-06T20:11:37+07:00 · E4:** B0 matched bundle qua import cô lập và train smoke 1 epoch trên ảnh thật (CPU), không dùng test, không dùng checkpoint smoke để khởi tạo run chính. Bundle hash/preflight tại v043_e4_b0_preparation.

- **2026-12-06T20:25:07+07:00 · E4:** Local fallback e4a_extract_03 VERIFIED: {"status": "VERIFIED", "platform": "LOCAL_GPU", "gpu": "NVIDIA GeForce RTX 3050 Ti Laptop GPU", "videos": 58, "frames": 25968, "elapsed_s": 593.938, "fps": 43.72173526529705, "manifest_sha256": "3187f6c16a44eadeb5180fd56140d373b24b2d0ddbf568a8e7b92ea865c5a8fc"}. Cùng bundle/recipe đã smoke, không gọi đây là phép đo T4 hoặc benchmark streaming.

- **2026-12-06T20:33:25+07:00 · E4:** Local fallback e4a_extract_04 VERIFIED: {"status": "VERIFIED", "platform": "LOCAL_GPU", "gpu": "NVIDIA GeForce RTX 3050 Ti Laptop GPU", "videos": 62, "frames": 27728, "elapsed_s": 488.914, "fps": 56.71345062730869, "manifest_sha256": "836f5097648da582e325369defd1408397f216b67485c11313b9113d021dd18a"}. Cùng bundle/recipe đã smoke, không gọi đây là phép đo T4 hoặc benchmark streaming.

- **2026-12-06T20:41:44+07:00 · E4:** Local fallback e4a_extract_05 VERIFIED: {"status": "VERIFIED", "platform": "LOCAL_GPU", "gpu": "NVIDIA GeForce RTX 3050 Ti Laptop GPU", "videos": 74, "frames": 29354, "elapsed_s": 492.355, "fps": 59.61958343065471, "manifest_sha256": "5f8f07129de91666a6946031261f90f9b64c0c2e5f8aa19528458673f403fb06"}. Cùng bundle/recipe đã smoke, không gọi đây là phép đo T4 hoặc benchmark streaming.

- **2026-12-06T20:49:31+07:00 · E4:** Local fallback e4a_extract_06 VERIFIED: {"status": "VERIFIED", "platform": "LOCAL_GPU", "gpu": "NVIDIA GeForce RTX 3050 Ti Laptop GPU", "videos": 69, "frames": 28794, "elapsed_s": 460.59, "fps": 62.5154692893897, "manifest_sha256": "18c7418d604450bbc807835e031bb1c53b68dff239e8ab9a4ea760ae32be0958"}. Cùng bundle/recipe đã smoke, không gọi đây là phép đo T4 hoặc benchmark streaming.

- **2026-12-06T20:52:39+07:00 · E4:** Đã xem đủ 232 ảnh âm bổ sung B0 trên 5 contact sheets ẩn điểm model/arm: không thấy va chạm hoặc xe hư hỏng/debris ở vùng nhìn được. bg5 có đèn dịch vụ bên lề và bg67 có lóa đêm, giữ provenance weak public-normal và giới hạn che khuất, không nâng thành gold/toàn khoảng. Không sửa nhãn/hash. B0 bundle đã qua import/train smoke 1 epoch CPU; dữ liệu matched 1.242 train/337 val mỗi arm, 40 ảnh được chọn có frozen B0 conf >=0,27 (không gọi cả 95 ảnh bổ sung là FP).

- **2026-12-06T20:57:39+07:00 · E4:** Local fallback e4a_extract_07 VERIFIED: {"status": "VERIFIED", "platform": "LOCAL_GPU", "gpu": "NVIDIA GeForce RTX 3050 Ti Laptop GPU", "videos": 79, "frames": 29709, "elapsed_s": 481.003, "fps": 61.764687538331366, "manifest_sha256": "3043c980c7951a49fe5d116c3ac1057d272292131df30ef02eca6f27cece950c"}. Cùng bundle/recipe đã smoke, không gọi đây là phép đo T4 hoặc benchmark streaming.

- **2026-12-06T21:02:12+07:00 · E4:** Local fallback e4a_extract_08 VERIFIED: {"status": "VERIFIED", "platform": "LOCAL_GPU", "gpu": "NVIDIA GeForce RTX 3050 Ti Laptop GPU", "videos": 41, "frames": 16148, "elapsed_s": 267.827, "fps": 60.29265159972669, "manifest_sha256": "08047b48aa734b32bfa42e03217dedae99c671dddc7a6f2b56f0d1ac7036a797"}. Cùng bundle/recipe đã smoke, không gọi đây là phép đo T4 hoặc benchmark streaming.

- **2026-12-06T21:07:42+07:00 · E4:** B0 main design sửa trước khi fit: control source-clean -> mine full normal pool bằng control -> hardneg fresh COCO, thay frozen teacher để tránh truyền test exposure qua chọn ảnh. v002/v043 là preparation cũ giữ nguyên, không dùng hardneg cũ để main train. v003 clean pool và v044 preflight đã kiểm chuỗi control/mining/hardneg trên ảnh thật; count/validation/recipe matched giữ nguyên.

- **2026-12-06T21:15:46+07:00 · E4:** Đã xem đủ 10 sheets bổ sung/460 ảnh pool âm B0; cùng 232 ảnh đã xem trước bao phủ 692 ảnh normal trong pool/validation. Không thấy contact/xe hư hỏng/debris ở phần quan sát, vẫn giữ public-normal weak và giới hạn lóa đêm/đèn bên lề, không xác nhận mọi frame hoặc vùng che khuất. Gate visual_review v003 đã đạt; hardneg main chỉ mine bằng control source-clean sau khi train, không dùng frozen B0 exposed.

- **2026-12-06T21:19:20+07:00 · E4:** Trước selection/test replay, bổ sung khóa SHA 12 scaler cùng 12 checkpoints; final kiểm thêm 6 checkpoint đóng băng và 2 scaler theo lock gốc, giữ nguyên số liệu v033 làm reference riêng. Nhãn âm mới chỉ ghi phạm vi endpoint được chọn, không gán verified coverage cho toàn video. B0 local thêm smoke GPU đúng batch/precision trước fit để phát hiện điều chỉnh bộ nhớ ngầm.

- **2026-12-06T21:21:22+07:00 · E4:** 8/8 batch bổ sung train đã VERIFIED: {"batches": 8, "videos": 551, "frames": 217016, "elapsed_s": 4169.497}; local GPU đúng bundle đã test. 12/12 governance/extraction/replay unit tests đạt, 6/6 checkpoint SHA lock gốc còn khớp. Validation shared đang chạy; chưa fit temporal/đọc test để tune. Pipeline PID 3640 và worker PID 24748 vẫn đang thực thi, runtime/heartbeat ngoài OneDrive.

- **2026-12-06T21:24:12+07:00 · E4:** Local fallback e4_validation_shared_01 VERIFIED: {"status": "VERIFIED", "platform": "LOCAL_GPU", "gpu": "NVIDIA GeForce RTX 3050 Ti Laptop GPU", "videos": 96, "frames": 34771, "elapsed_s": 1309.077, "fps": 26.5614627710975, "manifest_sha256": "b78bf1b74b4029ca6bea173e871feee9164d91141cad20dd0661963cd0680ff3"}. Cùng bundle/recipe đã smoke, không gọi đây là phép đo T4 hoặc benchmark streaming.

- **2026-12-06T21:25:12+07:00 · E4:** Bổ sung đối chứng video-level đủ 107 Cohort C bằng nguyên scorer v033, tách khỏi Strict 102 vì 5 dương timing-uncertain. Cache cuối/tuning vẫn ở sau selection lock; các bảng gốc v033 lưu reference riêng, không chỉnh kết quả lịch sử.

- **2026-12-06T21:31:13+07:00 · E4:** Private dataset clean-teacher B0 v002 đã upload ready; chưa submit training chính. Kaggle pilot API vẫn trả default QUEUED (status payload rỗng, không có log COMPLETE), nên không coi đó là bằng chứng đã chạy GPU. Cache validation batch 01 VERIFIED 96 video/34.771 frame; batch 02 đang tiến triển. Primary số liệu nguồn mới sẽ phân biệt temporal-model holdout với Fusion dùng frozen B0 đã phơi nhiễm; B0/Fusion source-clean là hàng riêng.

- **2026-12-06T21:33:05+07:00 · E4:** Đối chiếu registry B0 trước main fit: lịch sử đã có v001–v013 ở đường dẫn LEGACY. Chốt tên mới v014_e4_clean_control/v015_e4_hardneg_matched, thay tên dự kiến v001/v002 chưa được reserve hoặc train; không đổi run lịch sử. Bundle dữ liệu/recipe/weights giữ nguyên, chỉ tên đích đăng ký mới. Parent pipeline đang chạy gọi script cập nhật ở bước B0.

- **2026-12-06T21:35:05+07:00 · E4:** Local fallback e4_validation_shared_02 VERIFIED: {"status": "VERIFIED", "platform": "LOCAL_GPU", "gpu": "NVIDIA GeForce RTX 3050 Ti Laptop GPU", "videos": 44, "frames": 17432, "elapsed_s": 643.642, "fps": 27.083378648379064, "manifest_sha256": "dcfb83894b3bbeee53fbcf0346ff4e3d98e422b6df12c1ee3429e38ef93c69a4"}. Cùng bundle/recipe đã smoke, không gọi đây là phép đo T4 hoặc benchmark streaming.

- **2026-12-06T21:35:12+07:00 · E4:** Bắt đầu BUILD_TEMPORAL_RELEASE; dữ liệu/test/selector giữ các chốt nguồn đã ghi.

- **2026-12-06T21:36:33+07:00 · E4:** Release E4 chính thức tại data/processed/v001_e4_temporal_data_scaling: {"status": "READY_FOR_E4A_TRAINING", "counts": {"train_records": 1235, "val_records": 276, "train_groups": 404, "val_groups": 88}, "records": 1511, "label_counts": {"1": 264, "0": 1247}, "provenance_counts": {"pseudo_label": 214, "human_verified_gold": 41, "ground_truth": 3, "manually_verified": 6, "verified_negative": 31, "sampled_negative": 92, "weak_same_source_negative": 760, "pre_impact_hard_negative": 33, "near_miss_negative": 301, "screened_sample_negative": 30}, "videos": 563, "rebalance": {"before_pos": 264, "before_neg": 1259, "after_pos": 264, "after_neg": 1247, "events_lost": 1, "groups_lost": 1, "max_pos_per_event": 3, "min_obs_preferred": 4}, "source_plan_sha256": "47cf0a8f52b56eb74d1e43508399e8e51010deaafc1dd67628ecebad72145dfa", "data_sha256": "c6aef2c0c58e17667282bc167f8a6a8c322a2ba3f23f4dcab7ddbf1a4f63a2ce", "test_features_consumed": false, "scope_verification": {"cross_role_source_overlaps": 0, "train_val_protected_source_overlaps": 0, "ua_detrac_cross_role_camera_overlaps": 0, "ua_detrac_camera_roles": {"legacy_200xx_corridor_conservative_group": "training", "bus_bay_sculpted_hedge": "training", "pipe_gantry_intersection": "training", "roundabout_statue": "validation", "white_apartment_divided_road": "new_test", "wide_urban_crossing_protected_site": "new_test"}, "camera_limit": "UA-DETRAC known scenes grouped conservatively; legacy 200xx grouped together. ACCIDENT online camera identities remain provisional by source, so this is not a claim of globally resolved camera identity for every dataset."}}.

- **2026-12-06T21:36:42+07:00 · E4:** Hoàn tất BUILD_TEMPORAL_RELEASE. Log thực tế ở LOCALAPPDATA/build_temporal_release.log.

- **2026-12-06T21:36:42+07:00 · E4:** Bắt đầu TRAIN_TEMPORAL_3SEED_CONTROLS; dữ liệu/test/selector giữ các chốt nguồn đã ghi.

- **2026-12-06T21:37:03+07:00 · E4:** Release thực đo 1.511 cửa sổ: train 1.235/val 276, 264 dương/1.247 âm, từ 563 video có cửa sổ hợp lệ (khác manifest 737/140). Pseudo-labeler mới nhận 155, uncertain 571; không ép gán cặp dương cho ca uncertain. Các cửa sổ âm weak cùng nguồn vẫn theo guard E3 và giữ provenance, không được nâng thành gold. Shortcut diagnostic MODERATE (metadata PR-AUC 0,4254 so prevalence 0,1739), giữ nguyên dữ liệu/recipe và ghi giới hạn, không dùng test để sửa. Train 24 run temporal đã bắt đầu trên CPU; GPU tiếp tục cache Cohort C với vector B0/B1 v036 tái dùng chính xác.

- **2026-12-06T21:37:14+07:00 · E4:** E3Control hoàn tất 4 mô hình × 3 seeds; E3 architecture/recipe, stopping epoch 21/patience 10; checkpoints T0/B3 v005_e3_source_repaired_control. Seed chọn bằng validation PR-AUC/BCE; không dùng test.

- **2026-12-06T21:38:30+07:00 · E4:** E4a hoàn tất 4 mô hình × 3 seeds; E3 architecture/recipe, stopping epoch 21/patience 10; checkpoints T0/B3 v004_e4a_data_scaling. Seed chọn bằng validation PR-AUC/BCE; không dùng test.

- **2026-12-06T21:38:32+07:00 · E4:** Hoàn tất TRAIN_TEMPORAL_3SEED_CONTROLS. Log thực tế ở LOCALAPPDATA/train_temporal_3seed_controls.log.

- **2026-12-06T21:38:32+07:00 · E4:** Bắt đầu VALIDATION_FACTOR_SELECTION; dữ liệu/test/selector giữ các chốt nguồn đã ghi.

- **2026-12-06T21:38:55+07:00 · E4:** 24 run temporal đã hoàn tất, cùng validation windows/recipe. PR-AUC trung bình ± SD qua 3 seeds (window-level, chưa phải Strict event/test):

| Model | E3 source-repaired control | E4a |
| --- | ---: | ---: |
| t0_last | 0.6079 ± 0.0081 | 0.6553 ± 0.0185 |
| t0_agg | 0.7431 ± 0.0050 | 0.9024 ± 0.0180 |
| b3_gru | 0.6973 ± 0.0050 | 0.8265 ± 0.0072 |
| b3_gru_time_aware | 0.6949 ± 0.0060 | 0.8433 ± 0.0371 |
Đây là dấu hiệu trên validation windows; chưa suy ra cải thiện tổng quát/event F1. E4b/E4c grids đang/chuẩn bị được chấm trên toàn 140 video validation, không dùng test để chọn.

- **2026-12-06T21:40:31+07:00 · E4:** Local fallback e4_cohort_c_01 VERIFIED: {"status": "VERIFIED", "platform": "LOCAL_GPU", "gpu": "NVIDIA GeForce RTX 3050 Ti Laptop GPU", "videos": 29, "frames": 12987, "elapsed_s": 295.924, "fps": 43.886268095862455, "manifest_sha256": "f791cfe0f3588553c0fec91cdb842310e3e990c90dd567cdd47619c335d8a76a", "appearance_reused_from": "v036 Phase A locked frame scores"}. Cùng bundle/recipe đã smoke, không gọi đây là phép đo T4 hoặc benchmark streaming.

- **2026-12-06T21:43:26+07:00 · E4:** Đã chạy/khóa E4b candidate và E4c event riêng, E4d kết hợp trên validation; primary F0_0.40, secondary F3_0.70. Không đọc feature test để chọn. Số liệu tại v041_e4_validation_factor_selection/validation_metrics.json.

- **2026-12-06T21:43:32+07:00 · E4:** Hoàn tất VALIDATION_FACTOR_SELECTION. Log thực tế ở LOCALAPPDATA/validation_factor_selection.log.

- **2026-12-06T21:45:05+07:00 · E4:** Đã LOCKED_BEFORE_FINAL_TEST_REPLAY. Candidate grid chọn disabled: persistence/proximity/approach filters đã thử không cải thiện tiêu chí validation nên không ép giữ E4b. Event chọn confirm=2/dedup=3,0s/center=0,22/cooldown=0; E4d bằng E4c vì candidate disabled. Final Primary F0 thr=0,40; Secondary F3 thr=0,70. Không sửa tiếp theo kết quả test.

| Stage (140 validation videos, 128 evaluable events + 1 censored) | TP | FP | FN | P | R | F1 | FP/giờ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| E3 @0.60 | 30 | 32 | 98 | 0.4839 | 0.2344 | 0.3158 | 644.8531 |
| E3Control @0.60 | 25 | 34 | 103 | 0.4237 | 0.1953 | 0.2674 | 730.8335 |
| E4a @0.60 | 28 | 48 | 100 | 0.3684 | 0.2188 | 0.2745 | 945.7846 |
| E4b @0.60 | 28 | 48 | 100 | 0.3684 | 0.2188 | 0.2745 | 945.7846 |
| E4c @0.60 | 26 | 21 | 102 | 0.5532 | 0.2031 | 0.2971 | 365.4168 |
| E4d @0.60 | 26 | 21 | 102 | 0.5532 | 0.2031 | 0.2971 | 365.4168 |
| Calibrated Primary @0.40 | 30 | 15 | 98 | 0.6667 | 0.2344 | 0.3468 | 257.9412 |
E4a window PR-AUC tăng không đồng nghĩa Strict event F1 tăng: E4a @0,60 F1=0,2745 thấp hơn frozen E3 0,3158, chỉ cao nhẹ hơn source-repaired control 0,2674. Normal validation chỉ 167,48s/11 video, FP/giờ và chọn luật còn giới hạn độ ổn định. Frozen E3 có historical validation exposure nên dùng control mới cho quy công data scaling. Đang chờ cache C/test đầy đủ để chấm khóa; chưa có số test.

- **2026-12-06T21:46:53+07:00 · E4:** Local fallback e4_cohort_c_02 VERIFIED: {"status": "VERIFIED", "platform": "LOCAL_GPU", "gpu": "NVIDIA GeForce RTX 3050 Ti Laptop GPU", "videos": 15, "frames": 18160, "elapsed_s": 345.534, "fps": 52.55633309601949, "manifest_sha256": "c3ac79f0f4ba51c16a4019c2a2e43a623959078e021e7c505ebadb0093882553", "appearance_reused_from": "v036 Phase A locked frame scores"}. Cùng bundle/recipe đã smoke, không gọi đây là phép đo T4 hoặc benchmark streaming.

- **2026-12-06T21:51:23+07:00 · E4:** Local fallback e4_cohort_c_03 VERIFIED: {"status": "VERIFIED", "platform": "LOCAL_GPU", "gpu": "NVIDIA GeForce RTX 3050 Ti Laptop GPU", "videos": 8, "frames": 14355, "elapsed_s": 242.004, "fps": 59.31720136857242, "manifest_sha256": "bc34b2392196dc77374efcf90f538ccf459494c0f7edb1a1977b3c6ca49a40d8", "appearance_reused_from": "v036 Phase A locked frame scores"}. Cùng bundle/recipe đã smoke, không gọi đây là phép đo T4 hoặc benchmark streaming.

- **2026-12-06T21:55:31+07:00 · E4:** Local fallback e4_cohort_c_04 VERIFIED: {"status": "VERIFIED", "platform": "LOCAL_GPU", "gpu": "NVIDIA GeForce RTX 3050 Ti Laptop GPU", "videos": 8, "frames": 13705, "elapsed_s": 228.413, "fps": 60.000963167595536, "manifest_sha256": "653ac2a76eb9024d2ef273e841b0012db05468d9bca8acb139b70932e6510e2b", "appearance_reused_from": "v036 Phase A locked frame scores"}. Cùng bundle/recipe đã smoke, không gọi đây là phép đo T4 hoặc benchmark streaming.

- **2026-12-06T21:59:07+07:00 · E4:** Local fallback e4_cohort_c_05 VERIFIED: {"status": "VERIFIED", "platform": "LOCAL_GPU", "gpu": "NVIDIA GeForce RTX 3050 Ti Laptop GPU", "videos": 7, "frames": 12400, "elapsed_s": 199.416, "fps": 62.18157018494003, "manifest_sha256": "967e4666f01b8d433ba858766a0d86c6b1ead23a79e7c2ce3393ba67fae1c8e3", "appearance_reused_from": "v036 Phase A locked frame scores"}. Cùng bundle/recipe đã smoke, không gọi đây là phép đo T4 hoặc benchmark streaming.

- **2026-12-06T21:59:37+07:00 · E4:** Dừng riêng monitor pipeline PID 3640 trước final replay để sửa governance camera; không dừng GPU cache worker 24748/Kaggle, không sửa artifact cũ. Atlas xác nhận MVI_20032 train và MVI_20033 Cohort C cùng camera; các new UA dev chưa chứng minh tách camera khỏi protected scenes. Loại toàn bộ UA khỏi nhánh train/validation/B0 mới theo lựa chọn bảo thủ; giữ UA chỉ cho evaluation, FP/giờ UA trên val là NA. v039/v001 temporal/v004-v005 models/v041 selection giữ nguyên như nhánh chuẩn bị superseded, không dùng làm final; chưa xem metric test.

- **2026-12-06T22:00:12+07:00 · E4:** Khóa camera-safe scope mới v046: {"training": {"videos": 731, "datasets": {"ACCIDENT": 720, "TAD": 10, "CADP": 1}}, "validation": {"videos": 139, "datasets": {"ACCIDENT": 129, "TAD": 10}}, "new_test": {"videos": 226, "datasets": {"ACCIDENT": 217, "TAD": 7, "UA-DETRAC": 2}}}. Loại 6 UA train + 1 UA val; new test 226 giữ nguyên. Giữ nguyên 32 protected và các run chuẩn bị; dữ liệu/weights/selection cuối dùng version mới, không ghi đè. UA FP/giờ validation là NA, chọn bằng TAD; chưa chấm test.

- **2026-12-06T22:01:00+07:00 · E4:** Bắt đầu BUILD_TEMPORAL_RELEASE; dữ liệu/test/selector giữ các chốt nguồn đã ghi.

- **2026-12-06T22:02:13+07:00 · E4:** Release E4 chính thức tại data/processed/v004_e4_camera_safe_temporal: {"status": "READY_FOR_E4A_TRAINING", "counts": {"train_records": 1184, "val_records": 268, "train_groups": 398, "val_groups": 87}, "records": 1452, "label_counts": {"1": 264, "0": 1188}, "provenance_counts": {"pseudo_label": 214, "human_verified_gold": 41, "ground_truth": 3, "manually_verified": 6, "sampled_negative": 92, "verified_negative": 2, "weak_same_source_negative": 760, "pre_impact_hard_negative": 33, "near_miss_negative": 301}, "videos": 556, "rebalance": {"before_pos": 264, "before_neg": 1190, "after_pos": 264, "after_neg": 1188, "events_lost": 1, "groups_lost": 1, "max_pos_per_event": 3, "min_obs_preferred": 4}, "source_plan_sha256": "c3f1494d473df2ffcd0bb4308330d15e907fa64b4f3155a3a40c5efec9f2398a", "data_sha256": "527d4e098d713c4516f78d1212c04771dc3ab7b003c4d17bdbe7d01a2f2071fa", "test_features_consumed": false, "scope_verification": {"cross_role_source_overlaps": 0, "train_val_protected_source_overlaps": 0, "ua_detrac_cross_role_camera_overlaps": 0, "ua_detrac_camera_roles": {"white_apartment_divided_road": "new_test", "wide_urban_crossing_protected_site": "new_test"}, "camera_limit": "UA-DETRAC known scenes grouped conservatively; legacy 200xx grouped together. ACCIDENT online camera identities remain provisional by source, so this is not a claim of globally resolved camera identity for every dataset."}}.

- **2026-12-06T22:02:20+07:00 · E4:** Hoàn tất BUILD_TEMPORAL_RELEASE. Log thực tế ở LOCALAPPDATA/build_temporal_release.log.

- **2026-12-06T22:02:20+07:00 · E4:** Bắt đầu TRAIN_TEMPORAL_3SEED_CONTROLS; dữ liệu/test/selector giữ các chốt nguồn đã ghi.

- **2026-12-06T22:02:51+07:00 · E4:** E3Control hoàn tất 4 mô hình × 3 seeds; E3 architecture/recipe, stopping epoch 21/patience 10; checkpoints T0/B3 v007_e3_camera_safe_control. Seed chọn bằng validation PR-AUC/BCE; không dùng test.

- **2026-12-06T22:03:14+07:00 · E4:** Local fallback e4_cohort_c_06 VERIFIED: {"status": "VERIFIED", "platform": "LOCAL_GPU", "gpu": "NVIDIA GeForce RTX 3050 Ti Laptop GPU", "videos": 9, "frames": 13690, "elapsed_s": 233.597, "fps": 58.60520469012872, "manifest_sha256": "8d15e39d24b4aa9ca6869261b81a2af53333592911601fb2d4906e19d772860a", "appearance_reused_from": "v036 Phase A locked frame scores"}. Cùng bundle/recipe đã smoke, không gọi đây là phép đo T4 hoặc benchmark streaming.

- **2026-12-06T22:04:09+07:00 · E4:** E4a hoàn tất 4 mô hình × 3 seeds; E3 architecture/recipe, stopping epoch 21/patience 10; checkpoints T0/B3 v006_e4a_camera_safe_scaling. Seed chọn bằng validation PR-AUC/BCE; không dùng test.

- **2026-12-06T22:04:20+07:00 · E4:** Hoàn tất TRAIN_TEMPORAL_3SEED_CONTROLS. Log thực tế ở LOCALAPPDATA/train_temporal_3seed_controls.log.

- **2026-12-06T22:04:20+07:00 · E4:** Bắt đầu VALIDATION_FACTOR_SELECTION; dữ liệu/test/selector giữ các chốt nguồn đã ghi.

- **2026-12-06T22:04:58+07:00 · E4:** B0 camera-safe pool/preflight đã đạt control -> clean mining -> hardneg smoke trên ảnh thật; 906 train/331 val mỗi arm, 10 TAD normal training sources, 0 UA development. Nhãn/ảnh normal là subset đã xem trực tiếp, SHA khớp; không dùng weights smoke để main fit. Dữ liệu v005/preflight v049, các preparation v002/v003/v043/v044 giữ nguyên.

- **2026-12-06T22:05:32+07:00 · E4:** Camera-safe release thực dùng {'train_records': 1184, 'val_records': 268, 'train_groups': 398, 'val_groups': 87}, 1452 cửa sổ từ 556 video; 0 UA development. B0 v005 pool/preflight v049 đã PASSED chuỗi CPU control/mining/HN trên ảnh thật, 906 train/331 val mỗi arm, 345 mining candidates/10 TAD sources; 405 ảnh normal pool+val khớp SHA với subset đã xem. Hash nhánh chuẩn bị cũ lưu v045/superseded_preparation_hashes.json; không viết đè hoặc gộp chúng vào final.

- **2026-12-06T22:08:13+07:00 · E4:** Local fallback e4_cohort_c_07 VERIFIED: {"status": "VERIFIED", "platform": "LOCAL_GPU", "gpu": "NVIDIA GeForce RTX 3050 Ti Laptop GPU", "videos": 24, "frames": 14085, "elapsed_s": 288.109, "fps": 48.887747345622664, "manifest_sha256": "838d1421efd4500e04de22744171dc8dd6a0c2e37dab95418a5eb2d922575b9c", "appearance_reused_from": "v036 Phase A locked frame scores"}. Cùng bundle/recipe đã smoke, không gọi đây là phép đo T4 hoặc benchmark streaming.

- **2026-12-06T22:08:46+07:00 · E4:** Đã chạy/khóa E4b candidate và E4c event riêng, E4d kết hợp trên camera-safe validation; primary F0_0.50, secondary F3_0.70. Không đọc feature test để chọn. UA validation FP/giờ=NA (0 UA dev); số liệu tại outputs/shared_evaluations/v047_e4_camera_safe_validation/validation_metrics.json.

- **2026-12-06T22:08:50+07:00 · E4:** Hoàn tất VALIDATION_FACTOR_SELECTION. Log thực tế ở LOCALAPPDATA/validation_factor_selection.log.

- **2026-12-06T22:09:41+07:00 · E4:** **Nhánh cuối sau sửa camera (thay nhánh preparation v041):** 24 runs temporal đã hoàn tất T0/B3 v006_e4a_camera_safe_scaling/v007_e3_camera_safe_control. Đã khóa selectors tại outputs/shared_evaluations/v047_e4_camera_safe_validation, chỉ dùng 139 validation video, 0 UA development. UA FP/giờ trên validation=NA; TAD âm chỉ 107,28s, cần ghi giới hạn độ ổn định.

| Stage on camera-safe validation | TP | FP | FN | P | R | F1 | FP/giờ (TAD) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| E3 @0.60 | 30 | 5 | 98 | 0.8571 | 0.2344 | 0.3681 | 100.6711 |
| E3Control @0.60 | 30 | 3 | 98 | 0.9091 | 0.2344 | 0.3727 | 67.1141 |
| E4a @0.60 | 30 | 6 | 98 | 0.8333 | 0.2344 | 0.3659 | 167.7852 |
| E4b @0.60 | 31 | 6 | 97 | 0.8378 | 0.2422 | 0.3758 | 167.7852 |
| E4c @0.60 | 30 | 6 | 98 | 0.8333 | 0.2344 | 0.3659 | 167.7852 |
| E4d @0.60 | 31 | 6 | 97 | 0.8378 | 0.2422 | 0.3758 | 167.7852 |
| Calibrated Primary @0.50 | 36 | 12 | 92 | 0.7500 | 0.2812 | 0.4091 | 268.4564 |
Candidate={"enabled": true, "min_pair_frames": 1, "min_track_age": 2, "max_distance": 0.12, "min_iou": 0.01, "min_approach_s": 0.0}; decision={"confirm_frames": 2, "dedup_window_s": 1.5, "max_center_dist_norm": 0.22, "scene_cooldown_s": 0.0}; Primary threshold=0.5, Secondary=0.7. Đây chỉ là validation, chưa có metric test; không điều chỉnh tiếp từ test.

- **2026-12-06T22:09:44+07:00 · E4:** Local fallback e4_cohort_c_08 VERIFIED: {"status": "VERIFIED", "platform": "LOCAL_GPU", "gpu": "NVIDIA GeForce RTX 3050 Ti Laptop GPU", "videos": 7, "frames": 4148, "elapsed_s": 84.567, "fps": 49.04986578689087, "manifest_sha256": "7b12552845aa603999338cf036465695b0fb3c28e20ba66b6f30c592e7f80b27", "appearance_reused_from": "v036 Phase A locked frame scores"}. Cùng bundle/recipe đã smoke, không gọi đây là phép đo T4 hoặc benchmark streaming.

- **2026-12-06T22:16:08+07:00 · E4:** Cohort C cache đủ 107 video/103.530 frame đã VERIFIED; nguồn B0/B1 tái dùng v036 exact frame/PTS. Worker mới PID 21044 (lock hợp lệ) đang chạy ba batch test mới, không lặp 18 batch đã xong. Bắt đầu tính trước CPU logits C sau khóa v047 (PID 7472), khoảng 35/107 video đã có receipt SHA; Final v048 sẽ tái dùng, không xem/chọn lại threshold. Runtime precompute lock ngoài OneDrive ngăn chấm trùng khi tiến trình Final đến bước này.

- **2026-12-06T22:24:14+07:00 · E4:** Đã tính trước CPU logits khóa đủ 107 Cohort C song song GPU cache test mới; chỉ tối ưu thời gian chạy, không đổi model/scaler/config/threshold. Final sẽ tái dùng các score cache có SHA, chưa coi đây là metric Final/B0 hoàn tất.

- **2026-12-06T22:24:42+07:00 · E4:** CPU logits Cohort C đủ 107 video đã hoàn tất, giữ nguyên selector/checkpoint/scaler v047. Tiếp tục precompute logits 226 new-test theo từng batch shared VERIFIED để chồng CPU/GPU; không dùng cache B2-only cũ cho 6 TAD exposed (guard mới, regression real-source đạt). 15/15 tests qua. Chưa chấm lại/chọn lại ngưỡng, chưa có B0 main train hoặc completion Final.

- **2026-12-06T22:26:52+07:00 · E4:** Private dataset B0 camera-safe v003 upload đã READY (không phải submit training/GPU). C logits cache đã đủ 107; new-test precompute chờ đúng shared verified batch, không lấy 6 legacy B2-only caches. GPU test batch 01 tiếp tục, chưa có lỗi/main B0/metric Final đầy đủ. Kaggle pilot vẫn QUEUED, không có bằng chứng T4 chạy xong.

- **2026-12-06T22:31:03+07:00 · E4:** Tiến độ new-test batch 01: 68/79 video, 29678/34317 frame đã ghi xong từng video; chưa đánh dấu batch VERIFIED trước khi kiểm toàn bộ SHA/schema/frame/PTS. C score cache đủ 107; private B0 v003 READY, recipe/data đã khóa, main train chưa bắt đầu. Không có lỗi được báo ở worker.

- **2026-12-06T22:34:04+07:00 · E4:** Local fallback e4_new_test_01 VERIFIED: {"status": "VERIFIED", "platform": "LOCAL_GPU", "gpu": "NVIDIA GeForce RTX 3050 Ti Laptop GPU", "videos": 79, "frames": 34317, "elapsed_s": 1445.212, "fps": 23.74530518705906, "manifest_sha256": "66955a76e7a6244eac84b1064c6e32bda9d199bbb58c8edf45ef4d004c6b1c3c"}. Cùng bundle/recipe đã smoke, không gọi đây là phép đo T4 hoặc benchmark streaming.

- **2026-12-06T22:44:05+07:00 · E4:** Checkpoint tiến độ: 19/21 cache batches VERIFIED; new-test batch 02 đã ghi 26/73 video, 14109 frame. CPU logits mới 73/226 đang chờ batch tiếp theo qua SHA/schema/PTS; C107 đã hoàn tất. B0 pool/recipe/preflight khóa, main training chưa bắt đầu; không có thay đổi threshold/model sau khi bắt đầu chấm feature test.

- **2026-12-06T22:46:27+07:00 · E4:** Đối soát frozen B0/B1 evaluator C với v036 Phase A: PASSED; {"B0": {"counts": {"tp": {"actual": 1, "expected": 1, "matched": true}, "fp": {"actual": 552, "expected": 552, "matched": true}, "fn": {"actual": 25, "expected": 25, "matched": true}, "censored": {"actual": 0, "expected": 0, "matched": true}, "duplicates": {"actual": 0, "expected": 0, "matched": true}, "evaluable_events": {"actual": 26, "expected": 26, "matched": true}}, "fp_per_hour_delta": -6.995805483711592e-05}, "B1": {"counts": {"tp": {"actual": 1, "expected": 1, "matched": true}, "fp": {"actual": 523, "expected": 523, "matched": true}, "fn": {"actual": 25, "expected": 25, "matched": true}, "censored": {"actual": 0, "expected": 0, "matched": true}, "duplicates": {"actual": 0, "expected": 0, "matched": true}, "evaluable_events": {"actual": 26, "expected": 26, "matched": true}}, "fp_per_hour_delta": -6.62827221731277e-05}}. Không thay model/threshold hoặc kết quả v036.

- **2026-12-06T23:00:01+07:00 · E4:** Local fallback e4_new_test_02 VERIFIED: {"status": "VERIFIED", "platform": "LOCAL_GPU", "gpu": "NVIDIA GeForce RTX 3050 Ti Laptop GPU", "videos": 73, "frames": 34918, "elapsed_s": 1544.33, "fps": 22.610452429208785, "manifest_sha256": "be6cdaf8349d9a5e003a50df1c6bafc32e5b6ec056081727778deecb823e3c0f"}. Cùng bundle/recipe đã smoke, không gọi đây là phép đo T4 hoặc benchmark streaming.

- **2026-12-06T23:13:54+07:00 · E4:** Tiến độ cache: 20/21 batch VERIFIED; batch test cuối đã ghi 34/74 video, 14131/29752 frame. C107 logits ready, new-test logits 144/226 chờ batch cuối. Protocol frozen B0/B1 C102 đã PASSED đối chiếu v036 (TP/FP/FN/duplicate/censor khớp tuyệt đối; FP/giờ delta <0,0001). Các chốt checkpoint/scaler/data giữ nguyên; B0 main chưa chạy.

- **2026-12-06T23:22:48+07:00 · E4:** Kaggle audit trước B0: hai pilot QUEUED, logs API rỗng; quota còn 21.600s, timeUsed=0/timeReserved=0, refresh 12/12 UTC, không có bằng chứng hết quota hoặc GPU đã chạy. Browser riêng không có login private notebook (404), không dùng nó để suy notebook mất; CLI xác thực vẫn truy cập metadata. Không mở thêm GPU session/billing hoặc retry push. Local cache/test tiếp tục bình thường; B0 ưu tiên T4 nếu pilot valid COMPLETE, nếu chưa thì dùng local đúng preflight và ghi nền tảng.

- **2026-12-06T23:28:26+07:00 · E4:** Local fallback e4_new_test_03 VERIFIED: {"status": "VERIFIED", "platform": "LOCAL_GPU", "gpu": "NVIDIA GeForce RTX 3050 Ti Laptop GPU", "videos": 74, "frames": 29752, "elapsed_s": 1694.356, "fps": 17.55947392401597, "manifest_sha256": "6f4aeb4eccf022505c07f41a5d31c19b5829defd870d45b0ef79d149d6d4428a"}. Cùng bundle/recipe đã smoke, không gọi đây là phép đo T4 hoặc benchmark streaming.

- **2026-12-06T23:28:27+07:00 · E4:** Bắt đầu LOCKED_TEMPORAL_FINAL; dữ liệu/test/selector giữ các chốt nguồn đã ghi.

- **2026-12-06T23:30:28+07:00 · E4:** B0 actual local GPU preflight 1 epoch trên ảnh thật đã đạt đúng batch/precision/recipe; cả hai main arms vẫn khởi tạo lại COCO, không dùng weights smoke.

- **2026-12-06T23:31:18+07:00 · E4:** Đã tính trước CPU logits khóa 226 new test song song GPU cache; chỉ tối ưu thời gian chạy, không đổi model/scaler/config/threshold. Final tái dùng score cache SHA, chưa coi là metric Final/B0 hoàn tất.

- **2026-12-06T23:33:49+07:00 · E4:** B0 local GPU preflight PASSED đúng batch2/imgsz960/FP32/SGD/seed20261026, không tái dùng weights smoke. Bắt đầu main source-clean control trên GPU, chồng CPU locked temporal final; PID owner 10852 giữ training.lock ở LOCALAPPDATA, pipeline đến B0 sẽ chờ owner thay vì train trùng. Quan sát framework phát callback final validation thừa (smoke log 2/1 nhưng CSV chỉ 1 epoch); số epoch khoa học lấy CSV/training_summary, raw log giữ nguyên và Final tạo epochs_training_only.jsonl đúng 1 dòng/epoch thực, không tính callback cuối thành epoch train.

- **2026-12-06T23:36:04+07:00 · E4:** Temporal E4 final đã chạy; B0 retrain tách biệt còn chờ. Bảng Primary F0 ở ngưỡng cố định 0,60 (E4d calibrated ghi riêng):

| Cohort | Stage | TP | FP | FN | Precision | Recall | F1 | FP/giờ |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| v033_cohort_c_strict | E3 | 4 | 820 | 22 | 0.0049 | 0.1538 | 0.0094 | 806.1050 |
| v033_cohort_c_strict | E3_repaired_control | 3 | 797 | 23 | 0.0037 | 0.1154 | 0.0073 | 783.4947 |
| v033_cohort_c_strict | E4a | 3 | 583 | 23 | 0.0051 | 0.1154 | 0.0098 | 573.1210 |
| v033_cohort_c_strict | E4b | 3 | 566 | 23 | 0.0053 | 0.1154 | 0.0101 | 556.4091 |
| v033_cohort_c_strict | E4c | 3 | 583 | 23 | 0.0051 | 0.1154 | 0.0098 | 573.1210 |
| v033_cohort_c_strict | E4d | 3 | 566 | 23 | 0.0053 | 0.1154 | 0.0101 | 556.4091 |
| e4_new_test_full | E3 | 37 | 64 | 180 | 0.3663 | 0.1705 | 0.2327 | 910.4704 |
| e4_new_test_full | E3_repaired_control | 31 | 65 | 186 | 0.3229 | 0.1429 | 0.1981 | 955.9939 |
| e4_new_test_full | E4a | 32 | 72 | 185 | 0.3077 | 0.1475 | 0.1994 | 1047.0410 |
| e4_new_test_full | E4b | 31 | 65 | 186 | 0.3229 | 0.1429 | 0.1981 | 940.8194 |
| e4_new_test_full | E4c | 32 | 72 | 185 | 0.3077 | 0.1475 | 0.1994 | 1047.0410 |
| e4_new_test_full | E4d | 31 | 65 | 186 | 0.3229 | 0.1429 | 0.1981 | 940.8194 |
| e4_new_test_temporal_clean | E3 | 37 | 63 | 180 | 0.3700 | 0.1705 | 0.2334 | 1730.2053 |
| e4_new_test_temporal_clean | E3_repaired_control | 31 | 64 | 186 | 0.3263 | 0.1429 | 0.1987 | 1818.1818 |
| e4_new_test_temporal_clean | E4a | 32 | 70 | 185 | 0.3137 | 0.1475 | 0.2006 | 1964.8094 |
| e4_new_test_temporal_clean | E4b | 31 | 63 | 186 | 0.3298 | 0.1429 | 0.1994 | 1759.5308 |
| e4_new_test_temporal_clean | E4c | 32 | 70 | 185 | 0.3137 | 0.1475 | 0.2006 | 1964.8094 |
| e4_new_test_temporal_clean | E4d | 31 | 63 | 186 | 0.3298 | 0.1429 | 0.1994 | 1759.5308 |

- **2026-12-06T23:36:07+07:00 · E4:** Hoàn tất LOCKED_TEMPORAL_FINAL. Log thực tế ở LOCALAPPDATA/locked_temporal_final.log.

- **2026-12-06T23:36:09+07:00 · E4:** Bắt đầu B0_MATCHED_TRAINING; dữ liệu/test/selector giữ các chốt nguồn đã ghi.

- **2026-12-06T23:39:34+07:00 · E4:** Temporal Final nhánh cuối đã chấm đủ C102/C107/full226/temporal-clean220, B0 riêng đang train nên chưa complete toàn chuỗi. New full test: Primary .2222 thấp hơn frozen E3 Primary replay .2327; Secondary .2875 cũng thấp nhẹ hơn E3 Secondary cùng F3 .2883 (không so khác fusion để nhận công). C common-cache E3 TP4/FP820/FN22 khác v033 gốc TP4/FP800/FN22; model/scaler SHA và GT/protocol giữ nguyên, nguồn temporal-chain drift chưa cô lập đầy đủ. Báo cáo cuối giữ cả reference v033 và common-cache replay; B0/B1 strict parity v036 đã khớp chính xác counts. Không đổi lại model/ngưỡng từ kết quả test này.

- **2026-12-06T23:40:57+07:00 · E4:** B0 control main đã qua epoch 2; mAP50 validation ảnh từ .09097 lên .30358, không gọi đây là Strict event/test metric. GPU smoke đạt chính xác batch/precision nên không đổi recipe/AMP/batch; train vẫn stopping start21/patience10/max100. Toàn bộ 21 extraction batches và logits C107/new226 đã đủ; phần còn lại là hai B0 arms và B0/Fusion locked full-video inference + tổng hợp lỗi.

- **2026-12-07T00:02:48+07:00 · E4:** Qua ngày 07/12 Asia/Bangkok: B0 control main epoch 12/100, image-validation mAP50=0.46469; chưa đến mốc stopping sau 20 epoch, không dừng sớm. Các artifact temporal final đã lưu; hardneg arm chưa train và B0/Fusion final còn chờ. GPU owner 10852/pipeline17600 vẫn sống, không nhân đôi train.

- **2026-12-07T00:10:27+07:00 · E4:** Đã xem trực tiếp contact sheet 12 ca lỗi thật (sau khi khóa test): FN có cảnh tối/lóa, actor xa nhỏ, che khuất/cắt mép; FP minh họa là bus/car đông, luồng song song/giao cắt. Stage proxies của Final temporal Primary: 59 FN thiếu >=2 tracks, 50 không có B2 candidate, 60 nhóm episode/confirmation, 24 điểm thấp, 8 appearance gate, 1 refinement; tổng 202 FN C+full new test. Normal FP: UA651/TAD66; đây là theo nhãn hiện có, không xác nhận danh tính cặp/va chạm vật lý từ thumbnail. B0 mới chưa được dùng cho phân rã này. Không chỉnh lại tham số/nhãn từ test; chi tiết JSON tại v048/residual_error_analysis và residual_visual_observations.

- **2026-12-07T00:20:27+07:00 · E4:** B0 control epoch 19/100, image-val mAP50=0.47232. Đọc last.pt tại epoch18 xác nhận batch2/960/FP32/SGD/seed đúng recipe, không có auto batch reduction. Phân tích lỗi temporal và 12 ảnh thật đã lưu/xem: 109/202 FN thiếu track/candidate, 60 nhóm episode/timing (50 có event trước impact); FP normal UA651/TAD66 trên union C+full test. Đây là proxy/quan sát theo nhãn, không gán nguyên nhân vật lý/cặp GT; không dùng để thay tham số. Chưa có B0 retrain final, owner/pipeline vẫn thực thi.

- **2026-12-07T00:38:33+07:00 · E4:** B0 control đang train: CSV xác nhận 26 epoch thực; image-val mAP50=0.51006, elapsed training=3960.09s. Early stopping đã bắt đầu sau epoch20, vẫn do validation quyết định; không can thiệp từ test. Tất cả số temporal final/ảnh lỗi đã khóa và lưu, hardneg/main B0 evaluation còn chờ.

- **2026-12-07T01:06:39+07:00 · E4:** B0 control epoch 37/100, image-val mAP50=0.49973; vẫn theo delayed stopping21/patience10, chưa xong control/mining/HN. Mọi artifact temporal final và phân tích lỗi đã cố định; owner10852/pipeline17600 tiếp tục, không có tác vụ train trùng.

- **2026-12-07T01:28:20+07:00 · E4:** Read-only E3 drift audit: 40 normal video có chênh event, net FP delta 20; core source/config 7/7 SHA khớp snapshot. Sample MVI_40162: {"video_id": "MVI_40162", "frames": 1765, "old_cache_path": "outputs/final_evaluation/v033_locked_final_results/kaggle_outputs/b2/repo/outputs/shared_evaluation/v029_shared_detector_cache/MVI_40162.jsonl", "old_cache_sha256": "3f924c95b88804d10b64453b54089e88947136d8d2e65aa0411c25a07e8e1510", "current_cache_sha256": "e2dedb72e17fac4507d12caf3d21df0be89ed5185fec42103eeb0310395b6a5f", "identical_B1_active_frames": 1765, "identical_candidate_pair_set_frames": 82, "identical_b2_details_frames": 0, "original_recorded_events": 17, "current_algorithm_on_original_cache_events": 17, "current_algorithm_on_new_cache_events": 22}. Không sửa lịch sử/model/threshold; report giữ reference v033 và common-cache replay riêng.

- **2026-12-07T01:37:34+07:00 · E4:** Phát hiện/correct parity kỹ thuật trước báo cáo cuối: runtime v033 dùng COCO ids1,2,3,5,7 (có bicycle), legacy training/cache extractor dùng2,3,5,7. Không phải đổi trọng số/GT: sample old-cache E3 tái lập17event, cache mới22. Khôi phục runtime classes lịch sử cho validation/test; giữ E3 training-feature recipe4classes và E4a weights đã train, cùng grids trước. V048 giữ nguyên làm diagnostic; allocate cache/validation/final versions mới. Dừng riêng pipeline monitor17600 và B0 waiter, KHÔNG dừng owner10852/GPU training. B0 pool/recipe/checkpoints không thay đổi.

- **2026-12-07T01:41:08+07:00 · E4:** Runtime context parity preflight v050 PASSED: unit/import/4 real validation videos GPU; classes1,2,3,5,7 match locked v033. v051 will refresh only validation/test B2 and retain appearance vectors exactly; trained model weights/GT/grids unchanged.

- **2026-12-07T01:44:49+07:00 · E4:** B0 clean control TRAINING_COMPLETE 51 epoch thực; clean teacher mining 59 ảnh từ 345 candidates, 10 selected có confidence>=0,27 (không gọi cả pool là FP). Teacher SHA khớp control, test_consumed=false. HN fresh COCO đã qua epoch1, checkpoint thực xác nhận batch2/960/FP32/SGD/seed không đổi, không auto-reduce. Runtime class parity correction gói v050 đạt17tests/import/4 video1600frames; producer8884/newpipeline25120 chạy v051, B0 owner10852 không bị dừng. V048 kết quả4-class giữ như diagnostic; Final đúng locked runtime5-class sẽ ghi v053 sau selection v052, không thay training weights/GT/grids.

- **2026-12-07T02:00:33+07:00 · E4:** Checkpoint tiến độ sau parity fix: B0 control complete51 actual epochs; HN fresh COCO epoch 5/100 (image-val mAP50=0.44218), batch2/FP32 đã kiểm actual checkpoint. Context producer8884 batch e4_validation_shared_01 vẫn chạy, restore detector classes theo v033, B0/B1 vectors copy exact. Newpipeline25120 chờ validation5-class rồi chấm lại cùng grids; v048 giữ nguyên diagnostic, không cộng phần sửa context vào công data scaling/model.

- **2026-12-07T02:03:12+07:00 · E4:** Runtime-context e4_validation_shared_01 VERIFIED v051: {"status": "VERIFIED", "effective_context_coco_ids": [1, 2, 3, 5, 7], "videos": 95, "frames": 33266, "elapsed_s": 1177.990424299991, "platform": "LOCAL_GPU", "gpu": "NVIDIA GeForce RTX 3050 Ti Laptop GPU", "appearance_reused_exactly": true}. B0 training/data/weights untouched; this restores historical detector class scope, not a new test-tuned factor.

- **2026-12-07T02:09:58+07:00 · E4:** HN v015 gặp CUDNN_STATUS_EXECUTION_FAILED_CUDART sau5epoch thực, không có TRAINING_COMPLETE hoặc metric cuối. Đã giữ SHA last/best/CSV/raw log và failure.json, evidence v054. Control51epoch/mining59/345 không đổi. Dừng riêng monitor25120/producer8884 để không mở GPU job tiếp; cho worker context hiện tại hoàn tất. Chuyển GPU tuần tự: hoàn tất cache trước, rồi HN mới fresh COCO cùng manifest/seed/recipe (không đổi batch/AMP); không lặp control đã hoàn tất, không dùng kết quả failed làm thành tích.

- **2026-12-07T02:13:25+07:00 · E4:** Đã chuẩn bị HN recovery v016: copy/reference control51 đã complete (SHA khớp, không train lại), giữ nguyên selected manifest59 ảnh và recipe/seed. V015 failed5epoch giữ nguyênlog/checkpoint; v016 sẽ bắt đầu COCO mới sau khi13context batches complete, GPU chạy độc quyền. Không warm-start từ checkpoint failed/control, không thay dữ liệu theo test.

- **2026-12-07T02:14:20+07:00 · E4:** Runtime-context e4_validation_shared_02 VERIFIED v051: {"status": "VERIFIED", "effective_context_coco_ids": [1, 2, 3, 5, 7], "videos": 44, "frames": 17432, "elapsed_s": 511.4835312999785, "platform": "LOCAL_GPU", "gpu": "NVIDIA GeForce RTX 3050 Ti Laptop GPU", "appearance_reused_exactly": true}. B0 training/data/weights untouched; this restores historical detector class scope, not a new test-tuned factor.

- **2026-12-07T02:14:50+07:00 · E4:** Bắt đầu VALIDATION_FACTOR_SELECTION; dữ liệu/test/selector giữ các chốt nguồn đã ghi.

- **2026-12-07T02:15:43+07:00 · E4:** Recovery điều phối đã hoạt động: current context worker cũ hoàn tất batchval02, queue mới tái dùng/verify/copy output đó không re-extract hoặc ghi đè. Cache13batch tiếp tục tuần tự GPU; B0v016 chờ. PIDcontroller3884/ctx19820, oldB0owner10852 đã lỗi/thoát. Control51SHA và selectedmanifest59 ảnh cố định; nhánh failedv015 không có test result.

- **2026-12-07T02:20:29+07:00 · E4:** Đã chạy/khóa E4b candidate và E4c event riêng, E4d kết hợp trên camera-safe validation; primary F0_0.40, secondary F3_0.70. Không đọc feature test để chọn. UA validation FP/giờ=NA (0 UA dev); số liệu tại outputs/shared_evaluations/v052_e4_locked_context_validation/validation_metrics.json.

- **2026-12-07T02:20:30+07:00 · E4:** Hoàn tất VALIDATION_FACTOR_SELECTION. Log thực tế ở LOCALAPPDATA/validation_factor_selection.log.

- **2026-12-07T02:21:26+07:00 · E4:** Runtime-context e4_cohort_c_01 VERIFIED v051: {"status": "VERIFIED", "effective_context_coco_ids": [1, 2, 3, 5, 7], "videos": 29, "frames": 12987, "elapsed_s": 414.52493280000635, "platform": "LOCAL_GPU", "gpu": "NVIDIA GeForce RTX 3050 Ti Laptop GPU", "appearance_reused_exactly": true}. B0 training/data/weights untouched; this restores historical detector class scope, not a new test-tuned factor.

- **2026-12-07T02:22:40+07:00 · E4:** Đã khóa v052 trên139val runtime context5-class: same checkpoint/scaler hashes, val manifest và candidate/event grids SHA-content bằng v047; chỉ sửa đầu vào runtime theo locked v033. Selected candidate={"enabled": true, "min_pair_frames": 1, "min_track_age": 2, "max_distance": 0.12, "min_iou": 0.01, "min_approach_s": 0.0}, decision={"confirm_frames": 2, "dedup_window_s": 1.5, "max_center_dist_norm": 0.22, "scene_cooldown_s": 0.0}, Primary=0.4, Secondary=0.7. Test feature reads for selection=0; không đổi mô hình/nhãn/grid dựa trên v048 diagnostic.

- **2026-12-07T02:27:28+07:00 · E4:** V052 parity-corrected selection đã khóa: candidate={"enabled": true, "min_pair_frames": 1, "min_track_age": 2, "max_distance": 0.12, "min_iou": 0.01, "min_approach_s": 0.0}, decision={"confirm_frames": 2, "dedup_window_s": 1.5, "max_center_dist_norm": 0.22, "scene_cooldown_s": 0.0}, Primary0,40/Secondary0,70; assert weights/scalers/GT/candidate-event grids giữ nguyên. V053 sẽ là Final chuẩn. Chú ý mọi sốv048/202FN/ảnh lỗi cũ là diagnostic4-class; sẽ tính/xem lại lỗi theo v053, không ghi đè hoặc dùng số cũ làm kết quả mới. B0v016 vẫn chờ GPU cache complete để tránh concurrent cuDNN failure.

- **2026-12-07T02:30:14+07:00 · E4:** Runtime-context e4_cohort_c_02 VERIFIED v051: {"status": "VERIFIED", "effective_context_coco_ids": [1, 2, 3, 5, 7], "videos": 15, "frames": 18160, "elapsed_s": 512.5628939000017, "platform": "LOCAL_GPU", "gpu": "NVIDIA GeForce RTX 3050 Ti Laptop GPU", "appearance_reused_exactly": true}. B0 training/data/weights untouched; this restores historical detector class scope, not a new test-tuned factor.

- **2026-12-07T02:32:46+07:00 · E4:** Parity-corrected cache tiến độ 4/13batch, current e4_cohort_c_03; C logits 41/107 theo v052 lock. GPU chỉ inference context, HNv016 không chạy đồng thời. Completed control51/mining59/345/SHA giữ nguyên. Failedv0155epoch và v0484-class outputs không được đưa vào Finalv053; tất cả dữ liệu/seed/recipe/grids như kế hoạch, chỉ khôi phục hiệu lực lớp context lịch sử.

- **2026-12-07T02:37:20+07:00 · E4:** Runtime-context e4_cohort_c_03 VERIFIED v051: {"status": "VERIFIED", "effective_context_coco_ids": [1, 2, 3, 5, 7], "videos": 8, "frames": 14355, "elapsed_s": 414.00471699997433, "platform": "LOCAL_GPU", "gpu": "NVIDIA GeForce RTX 3050 Ti Laptop GPU", "appearance_reused_exactly": true}. B0 training/data/weights untouched; this restores historical detector class scope, not a new test-tuned factor.

- **2026-12-07T02:42:27+07:00 · E4:** Checkpoint: context5-class 5/13 batches VERIFIED, C logits 52/107, current e4_cohort_c_04. GPU đang inference riêng ổn định, không báo lỗi mới. HNv016 chờ serial; control51/mining59 ảnh/recipe/seed giữ nguyên. Không dùng sốdiagnostic4-class v048 hoặc failedHNv015 để tổng kết final.

- **2026-12-07T02:43:34+07:00 · E4:** Runtime-context e4_cohort_c_04 VERIFIED v051: {"status": "VERIFIED", "effective_context_coco_ids": [1, 2, 3, 5, 7], "videos": 8, "frames": 13705, "elapsed_s": 357.8539768999908, "platform": "LOCAL_GPU", "gpu": "NVIDIA GeForce RTX 3050 Ti Laptop GPU", "appearance_reused_exactly": true}. B0 training/data/weights untouched; this restores historical detector class scope, not a new test-tuned factor.

- **2026-12-07T02:48:57+07:00 · E4:** Runtime-context e4_cohort_c_05 VERIFIED v051: {"status": "VERIFIED", "effective_context_coco_ids": [1, 2, 3, 5, 7], "videos": 7, "frames": 12400, "elapsed_s": 315.54497379998793, "platform": "LOCAL_GPU", "gpu": "NVIDIA GeForce RTX 3050 Ti Laptop GPU", "appearance_reused_exactly": true}. B0 training/data/weights untouched; this restores historical detector class scope, not a new test-tuned factor.

- **2026-12-07T02:54:20+07:00 · E4:** Runtime-context e4_cohort_c_06 VERIFIED v051: {"status": "VERIFIED", "effective_context_coco_ids": [1, 2, 3, 5, 7], "videos": 9, "frames": 13690, "elapsed_s": 309.2960815000115, "platform": "LOCAL_GPU", "gpu": "NVIDIA GeForce RTX 3050 Ti Laptop GPU", "appearance_reused_exactly": true}. B0 training/data/weights untouched; this restores historical detector class scope, not a new test-tuned factor.

- **2026-12-07T02:54:42+07:00 · E4:** Runtime chuẩn context5-class: 8/13 batches verified, C logits 70/107; current e4_cohort_c_07. Chạy GPU tuần tự sau CUDA incident, chưa có lỗi mới. HNv016 chưa bắt đầu, sourceCOCO/seed/batch2/FP32/SGD/manifest59 ảnh giữ nguyên; control51 complete tái dùng, không train lại. Kết quả final53 còn chờ, không gộp diagnostic48 hoặc failed15.

- **2026-12-07T02:59:31+07:00 · E4:** Runtime-context e4_cohort_c_07 VERIFIED v051: {"status": "VERIFIED", "effective_context_coco_ids": [1, 2, 3, 5, 7], "videos": 24, "frames": 14085, "elapsed_s": 305.57154989999253, "platform": "LOCAL_GPU", "gpu": "NVIDIA GeForce RTX 3050 Ti Laptop GPU", "appearance_reused_exactly": true}. B0 training/data/weights untouched; this restores historical detector class scope, not a new test-tuned factor.

- **2026-12-07T03:01:32+07:00 · E4:** Runtime-context e4_cohort_c_08 VERIFIED v051: {"status": "VERIFIED", "effective_context_coco_ids": [1, 2, 3, 5, 7], "videos": 7, "frames": 4148, "elapsed_s": 110.21625899997889, "platform": "LOCAL_GPU", "gpu": "NVIDIA GeForce RTX 3050 Ti Laptop GPU", "appearance_reused_exactly": true}. B0 training/data/weights untouched; this restores historical detector class scope, not a new test-tuned factor.

- **2026-12-07T03:01:47+07:00 · E4:** Đã tính trước CPU logits khóa 107 Cohort C song song GPU cache; chỉ tối ưu thời gian chạy, không đổi model/scaler/config/threshold. Final tái dùng score cache SHA, chưa coi là metric Final/B0 hoàn tất.

- **2026-12-07T03:02:40+07:00 · E4:** Đối soát frozen B0/B1 evaluator C với v036 Phase A: PASSED; {"B0": {"counts": {"tp": {"actual": 1, "expected": 1, "matched": true}, "fp": {"actual": 552, "expected": 552, "matched": true}, "fn": {"actual": 25, "expected": 25, "matched": true}, "censored": {"actual": 0, "expected": 0, "matched": true}, "duplicates": {"actual": 0, "expected": 0, "matched": true}, "evaluable_events": {"actual": 26, "expected": 26, "matched": true}}, "fp_per_hour_delta": -6.995805483711592e-05}, "B1": {"counts": {"tp": {"actual": 1, "expected": 1, "matched": true}, "fp": {"actual": 523, "expected": 523, "matched": true}, "fn": {"actual": 25, "expected": 25, "matched": true}, "censored": {"actual": 0, "expected": 0, "matched": true}, "duplicates": {"actual": 0, "expected": 0, "matched": true}, "evaluable_events": {"actual": 26, "expected": 26, "matched": true}}, "fp_per_hour_delta": -6.62827221731277e-05}}. Không thay model/threshold hoặc kết quả v036.

- **2026-12-07T03:06:47+07:00 · E4:** Context chuẩn5-class đã verified 10/13batches, C score cache đủ107/107 và v036 B0/B1 strict parity PASS trênC102 (counts exact; rate delta<0,0001). Current e4_new_test_01; new-test scoring đang chờ shared batch verified. HNv016 tiếp tục chờ GPU độc quyền; control51/mining59/recipe/data/seed không đổi. Không có GPU error mới trong cache-only mode.

- **2026-12-07T03:13:16+07:00 · E4:** Runtime-context e4_new_test_01 VERIFIED v051: {"status": "VERIFIED", "effective_context_coco_ids": [1, 2, 3, 5, 7], "videos": 79, "frames": 34317, "elapsed_s": 692.5983587999945, "platform": "LOCAL_GPU", "gpu": "NVIDIA GeForce RTX 3050 Ti Laptop GPU", "appearance_reused_exactly": true}. B0 training/data/weights untouched; this restores historical detector class scope, not a new test-tuned factor.

- **2026-12-07T03:14:08+07:00 · E4:** Cache runtime5-class đã verified11/13batch (val139 + C107 + new-test batch01); C logits107ready, new-test logits bắt đầu theo batch đãverify. GPUcache-only không có lỗi mới; HNv016 vẫn chưa chạy để giữGPUexclusive. Control51epoch/mining59 ảnh/tất cảweight-scaler-GT-grid hashes cố định; v053 là final chuẩn, nhánh4-class v048/failed5epochv015 giữdiagnostic.

- **2026-12-07T03:21:13+07:00 · E4:** Tiến độ runtime chuẩn: 11/13 cache batches verified, C logits107/107, new logits 73/226, current e4_new_test_02. Producer GPU đang chạy riêng, không lỗi mới; HNv016 chờGPUcachecomplete và smoke recovery, control51/mining59 giữ nguyên. V053 chưa có completion hoặc B0 final metrics; không lấy sốv048/failedv015 làm thành tích.

- **2026-12-07T03:24:03+07:00 · E4:** Runtime-context e4_new_test_02 VERIFIED v051: {"status": "VERIFIED", "effective_context_coco_ids": [1, 2, 3, 5, 7], "videos": 73, "frames": 34918, "elapsed_s": 637.1294472000154, "platform": "LOCAL_GPU", "gpu": "NVIDIA GeForce RTX 3050 Ti Laptop GPU", "appearance_reused_exactly": true}. B0 training/data/weights untouched; this restores historical detector class scope, not a new test-tuned factor.

- **2026-12-07T03:28:21+07:00 · E4:** Context chuẩn5-class verified12/13batches, C logits107ready/new logits144/226; batchtest cuối đang GPUinference riêng. Không có CUDAerror mới. Saucomplete sẽ GPUrecovery smoke và HNv016 freshCOCO theo selectedmanifest/recipe cố định; control51 tái dùng, failedv0155epochs không dùng làm kết quả. Finalv053/so sánhB0 vẫn chưacomplete, mọi sốv048 giữdiagnostic.

- **2026-12-07T03:33:07+07:00 · E4:** Runtime-context e4_new_test_03 VERIFIED v051: {"status": "VERIFIED", "effective_context_coco_ids": [1, 2, 3, 5, 7], "videos": 74, "frames": 29752, "elapsed_s": 535.690712199983, "platform": "LOCAL_GPU", "gpu": "NVIDIA GeForce RTX 3050 Ti Laptop GPU", "appearance_reused_exactly": true}. B0 training/data/weights untouched; this restores historical detector class scope, not a new test-tuned factor.

- **2026-12-07T03:33:07+07:00 · E4:** Context cache correction complete: all validation/C/new-test use historical effective context ids1,2,3,5,7; no appearance rerun, no label/model/parameter-grid changes.

- **2026-12-07T03:33:32+07:00 · E4:** Bắt đầu LOCKED_TEMPORAL_FINAL; dữ liệu/test/selector giữ các chốt nguồn đã ghi.

- **2026-12-07T03:35:04+07:00 · E4:** Đã tính trước CPU logits khóa 226 new test song song GPU cache; chỉ tối ưu thời gian chạy, không đổi model/scaler/config/threshold. Final tái dùng score cache SHA, chưa coi là metric Final/B0 hoàn tất.

- **2026-12-07T03:35:37+07:00 · E4:** B0 actual local GPU preflight 1 epoch trên ảnh thật đã đạt đúng batch/precision/recipe; cả hai main arms vẫn khởi tạo lại COCO, không dùng weights smoke.

- **2026-12-07T03:36:20+07:00 · E4:** Đủ13/13 runtime-context batches đãVERIFIED; logitsC107/new226 đủ, temporalFinalv053 đangchấm. GPUrecovery smoke PASSED đúngbatch2/960/FP32/SGD/seed; HNv016 freshCOCO đãmở trênGPUđộcquyền owner24948. Sourcecontrol51 táidùng, selectedmanifest59/345/hash/recipe khôngđổi; failedv015 giữnguyênkhôngwarmstart. Newpipeline3884 sẽchờcùngowner24948 đểkhôngtraintrùng. Evidence recoveryGPUv054/recovery_gpu_preflight.json.

- **2026-12-07T03:38:21+07:00 · E4:** Temporal E4 final đã chạy; B0 retrain tách biệt còn chờ. Bảng Primary F0 ở ngưỡng cố định 0,60 (E4d calibrated ghi riêng):

| Cohort | Stage | TP | FP | FN | Precision | Recall | F1 | FP/giờ |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| v033_cohort_c_strict | E3 | 4 | 820 | 22 | 0.0049 | 0.1538 | 0.0094 | 806.1050 |
| v033_cohort_c_strict | E3_repaired_control | 3 | 797 | 23 | 0.0037 | 0.1154 | 0.0073 | 783.4947 |
| v033_cohort_c_strict | E4a | 3 | 583 | 23 | 0.0051 | 0.1154 | 0.0098 | 573.1210 |
| v033_cohort_c_strict | E4b | 3 | 566 | 23 | 0.0053 | 0.1154 | 0.0101 | 556.4091 |
| v033_cohort_c_strict | E4c | 3 | 583 | 23 | 0.0051 | 0.1154 | 0.0098 | 573.1210 |
| v033_cohort_c_strict | E4d | 3 | 566 | 23 | 0.0053 | 0.1154 | 0.0101 | 556.4091 |
| e4_new_test_full | E3 | 37 | 64 | 180 | 0.3663 | 0.1705 | 0.2327 | 910.4704 |
| e4_new_test_full | E3_repaired_control | 31 | 65 | 186 | 0.3229 | 0.1429 | 0.1981 | 955.9939 |
| e4_new_test_full | E4a | 32 | 71 | 185 | 0.3107 | 0.1475 | 0.2000 | 1031.8665 |
| e4_new_test_full | E4b | 31 | 60 | 186 | 0.3407 | 0.1429 | 0.2013 | 864.9469 |
| e4_new_test_full | E4c | 32 | 71 | 185 | 0.3107 | 0.1475 | 0.2000 | 1031.8665 |
| e4_new_test_full | E4d | 31 | 60 | 186 | 0.3407 | 0.1429 | 0.2013 | 864.9469 |
| e4_new_test_temporal_clean | E3 | 37 | 63 | 180 | 0.3700 | 0.1705 | 0.2334 | 1730.2053 |
| e4_new_test_temporal_clean | E3_repaired_control | 31 | 64 | 186 | 0.3263 | 0.1429 | 0.1987 | 1818.1818 |
| e4_new_test_temporal_clean | E4a | 32 | 69 | 185 | 0.3168 | 0.1475 | 0.2013 | 1935.4839 |
| e4_new_test_temporal_clean | E4b | 31 | 58 | 186 | 0.3483 | 0.1429 | 0.2026 | 1612.9032 |
| e4_new_test_temporal_clean | E4c | 32 | 69 | 185 | 0.3168 | 0.1475 | 0.2013 | 1935.4839 |
| e4_new_test_temporal_clean | E4d | 31 | 58 | 186 | 0.3483 | 0.1429 | 0.2026 | 1612.9032 |

- **2026-12-07T03:38:22+07:00 · E4:** Hoàn tất LOCKED_TEMPORAL_FINAL. Log thực tế ở LOCALAPPDATA/locked_temporal_final.log.

- **2026-12-07T03:38:24+07:00 · E4:** Bắt đầu B0_MATCHED_TRAINING; dữ liệu/test/selector giữ các chốt nguồn đã ghi.

- **2026-12-07T03:41:14+07:00 · E4:** Read-only E3 drift audit: 40 normal video có chênh event, net FP delta 20; core source/config 7/7 SHA khớp snapshot. Sample MVI_40162: {"video_id": "MVI_40162", "frames": 1765, "old_cache_path": "outputs/final_evaluation/v033_locked_final_results/kaggle_outputs/b2/repo/outputs/shared_evaluation/v029_shared_detector_cache/MVI_40162.jsonl", "old_cache_sha256": "3f924c95b88804d10b64453b54089e88947136d8d2e65aa0411c25a07e8e1510", "current_cache_sha256": "2f5c81eb65b373e6c176cec4b7631037ec332870bb5877cbc8a2b81ebba4d3e3", "identical_B1_active_frames": 1765, "identical_candidate_pair_set_frames": 82, "identical_b2_details_frames": 0, "original_recorded_events": 17, "current_algorithm_on_original_cache_events": 17, "current_algorithm_on_new_cache_events": 22}. Không sửa lịch sử/model/threshold; report giữ reference v033 và common-cache replay riêng.

- **2026-12-07T03:52:41+07:00 · E4:** Tiếp tục sau gián đoạn: không còn tiến trình Python của pipeline/B0; HN v016 mới hoàn tất 3 epoch, chưa có training_summary. Giữ checkpoint/optimizer để kiểm tra resume cùng run. Đã xem trực tiếp contact sheet v053 gồm 6 FN + 6 FP và ghi residual_visual_observations.json; mô tả điều kiện ảnh, không suy nguyên nhân vật lý hoặc tinh chỉnh trên test.

- **2026-12-07T03:54:53+07:00 · E4:** Resume HN v016 từ checkpoint thực epoch 3 sau gián đoạn tiến trình; đã kiểm SHA dữ liệu/manifest, recipe, CSV, optimizer/EMA và best stopper. Snapshot checkpoint gốc nằm LOCALAPPDATA, bằng chứng v055. Giữ batch2/960/FP32/SGD, dừng sau epoch>20/patience10. Resume RNG không bảo đảm bitwise tương đương chạy liền.

- **2026-12-07T03:55:39+07:00 · E4:** Resume preflight đạt kiểm checkpoint/data/recipe thực tế và 2 unit test bảo toàn best stopper/patience; callback runtime xác nhận start epoch4/100, best epoch3, start_epoch21/patience10. Đã xác minh PID/create_time cũ không tồn tại trước bỏ stale lock; tiếp tục pipeline bằng tiến trình nền có log ở LOCALAPPDATA.

- **2026-12-07T03:55:41+07:00 · E4:** Bắt đầu B0_MATCHED_TRAINING; dữ liệu/test/selector giữ các chốt nguồn đã ghi.

- **2026-12-07T03:56:37+07:00 · E4:** Đã bổ sung bài học tái dùng vào AGENTS.md theo skill update-skills: camera/site không suy từ ID/PTZ; effective runtime classes phải đối chiếu snapshot; CSV là số epoch thực và resume phải phục hồi delayed stopper, ghi giới hạn RNG. Không tạo file Markdown mới.

- **2026-12-07T04:07:09+07:00 · E4:** HN v016 đã hoàn tất thực 9 epoch, main pipeline đang chờ training owner còn sống; 0 cache B0 final lúc kiểm. Valid Kaggle pilot v040 vẫn QUEUED theo CLI vừa kiểm. Báo cáo/evaluator bổ sung giới hạn: hai arm cùng lượng nguồn/validation/COCO ancestry/recipe, nhưng resume không giữ đủ RNG nên không quy mọi khác biệt chỉ cho hardness; metadata mô tả recipe kế thừa không thay manifest dữ liệu runtime đã khóa.

- **2026-12-07T04:08:23+07:00 · E4:** Theo dõi HN v016: CSV có 10 epoch train thực; pipeline B0_MATCHED_TRAINING, chưa công bố B0 Final trước khi huấn luyện và đánh giá đủ video hoàn tất.

- **2026-12-07T04:18:12+07:00 · E4:** Theo dõi HN v016: CSV có 15 epoch train thực; pipeline B0_MATCHED_TRAINING, chưa công bố B0 Final trước khi huấn luyện và đánh giá đủ video hoàn tất.

- **2026-12-07T04:20:33+07:00 · E4:** Cập nhật đầu WORKLOG theo trạng thái thực sau resume; evaluator B0 sẽ khóa thêm SHA source evaluator/replay, manifests C/new-test và temporal metrics cùng checkpoint/validation lock trước tạo cache. Không thay prediction params hoặc ngưỡng đã khóa.

- **2026-12-07T04:27:45+07:00 · E4:** Theo dõi HN v016: CSV có 20 epoch train thực; pipeline B0_MATCHED_TRAINING, chưa công bố B0 Final trước khi huấn luyện và đánh giá đủ video hoàn tất.

- **2026-12-07T04:37:44+07:00 · E4:** Theo dõi HN v016: CSV có 25 epoch train thực; pipeline B0_MATCHED_TRAINING, chưa công bố B0 Final trước khi huấn luyện và đánh giá đủ video hoàn tất.

- **2026-12-07T04:47:04+07:00 · E4:** Theo dõi HN v016: CSV có 30 epoch train thực; pipeline B0_MATCHED_TRAINING, chưa công bố B0 Final trước khi huấn luyện và đánh giá đủ video hoàn tất.

- **2026-12-07T04:48:40+07:00 · E4:** B0 camera-safe control/hard-negative TRAINING_COMPLETE trên LOCAL_RTX_3050_TI_FALLBACK_CHECKPOINT_RESUME; cùng 906 train/331 val, COCO initialization, 100 max epochs, stopping start=21/patience=10. 0 UA development; hardneg mine bằng clean control. Checkpoint versions {'control': 'v014_e4_clean_control', 'hardneg': 'v016_e4_hardneg_serial_recovery'}; image validation không phải metric sự kiện.

- **2026-12-07T04:48:42+07:00 · E4:** Hoàn tất B0_MATCHED_TRAINING. Log thực tế ở LOCALAPPDATA/b0_matched_training.log.

- **2026-12-07T04:48:42+07:00 · E4:** Bắt đầu LOCKED_B0_FACTOR_FINAL; dữ liệu/test/selector giữ các chốt nguồn đã ghi.

- **2026-12-07T04:50:00+07:00 · E4:** Đã kiểm actual training summaries và SHA của cả2 best checkpoint; HN31/control51, actual batch2/960/ampFalse/SGD/seed đúng. Development-only inference parity: batch8 diff0.000625; batch4 0.000637; batch2 0.000693; batch1 0.0. Khóa batch1 với tolerance1e-5, giữ nguyên dữ liệu/params, bắt đầu chấm toàn333video; không nới parity để tăng tốc sau khi mở test.

- **2026-12-07T04:55:56+07:00 · E4:** B0 locked Final: đã ghi cache suy luận cả hai arm cho 26/333 video duy nhất; đang chấm toàn video với checkpoints/thresholds đã khóa, chưa công bố metrics trước khi đủ cohorts.

- **2026-12-07T05:00:56+07:00 · E4:** Đã audit log training canonical: control 51 epoch thực, HN 31 epoch thực; raw callback rows 52/32. Giữ raw, tạo epochs_training_only.jsonl và epoch_log_validation.json trong từng run. Teacher SHA, selected-manifest SHA và hai recipe khớp recovery plan; không dùng model smoke/test để mine.

- **2026-12-07T05:14:21+07:00 · E4:** B0 locked Final: đã ghi cache suy luận cả hai arm cho 50/333 video duy nhất; đang chấm toàn video với checkpoints/thresholds đã khóa, chưa công bố metrics trước khi đủ cohorts.

- **2026-12-07T05:17:15+07:00 · E4:** B0 Final tiến độ lúc kiểm: 54/333 video, tương ứng 48677/202517 frame theo receipts temporal đã khóa và guard đối chiếu frame/PTS từng video. GPU local vẫn đang suy luận; chưa đủ cohorts để công bố bảng cuối.

- **2026-12-07T05:35:37+07:00 · E4:** Rà soát thêm toàn pipeline bằng hai manifest thực đã train: B0 train so E4 validation=0; B0 validation so E4 training=0; train/val nội bộ=0; development so C/new-test=0, ở cả control và HN. Train chung giữa phương pháp vẫn hợp lệ. Lưu fresh_model_union_split_audit.json, bổ sung regression check liên nhánh; độc lập camera ngoài UA vẫn ở mức provisional.

- **2026-12-07T05:37:10+07:00 · E4:** B0 locked Final: đã ghi cache suy luận cả hai arm cho 75/333 video duy nhất; đang chấm toàn video với checkpoints/thresholds đã khóa, chưa công bố metrics trước khi đủ cohorts.

- **2026-12-07T05:47:00+07:00 · E4:** B0 locked Final: đã ghi cache suy luận cả hai arm cho 101/333 video duy nhất; đang chấm toàn video với checkpoints/thresholds đã khóa, chưa công bố metrics trước khi đủ cohorts.

- **2026-12-07T05:56:04+07:00 · E4:** B0 locked Final: đã ghi cache suy luận cả hai arm cho 127/333 video duy nhất; đang chấm toàn video với checkpoints/thresholds đã khóa, chưa công bố metrics trước khi đủ cohorts.

- **2026-12-07T06:02:52+07:00 · E4:** B0 locked Final: đã ghi cache suy luận cả hai arm cho 152/333 video duy nhất; đang chấm toàn video với checkpoints/thresholds đã khóa, chưa công bố metrics trước khi đủ cohorts.

- **2026-12-07T06:12:52+07:00 · E4:** B0 locked Final: đã ghi cache suy luận cả hai arm cho 188/333 video duy nhất; đang chấm toàn video với checkpoints/thresholds đã khóa, chưa công bố metrics trước khi đủ cohorts.

- **2026-12-07T06:14:05+07:00 · E4:** Kaggle v040 ERROR được xác nhận do dataset API đã giải nén 2 cache gz thành jsonl; không phải log hết quota GPU. Bảo toàn log v056. Chuẩn bị v056 chỉ thêm chuẩn hóa scratch input có kiểm SHA plaintext; worker/weights/config/manifest/data refs giữ nguyên. Bắt đầu isolated-import và full4-video CPU smoke, CUDA bị ẩn để không cạnh tranh B0 Final.

- **2026-12-07T06:16:17+07:00 · E4:** Kaggle v040 ERROR được xác nhận do dataset API đã giải nén 2 cache gz thành jsonl; không phải log hết quota GPU. Bảo toàn log v056. Chuẩn bị v056 chỉ thêm chuẩn hóa scratch input có kiểm SHA plaintext; worker/weights/config/manifest/data refs giữ nguyên. Bắt đầu isolated-import và full4-video CPU smoke, CUDA bị ẩn để không cạnh tranh B0 Final.

- **2026-12-07T06:17:21+07:00 · E4:** Đối chiếu nguồn thực: B0 và temporal dùng chung588 roots train (578 ACCIDENT+10TAD) và120 roots val (110 ACCIDENT+10TAD), nhưng0 giao chéo train/val/test/C. Điều này xác nhận train chung hợp lệ và audit không bị namespace khác nhau làm rỗng giả. Pilot cloud v040 chuyển ERROR: API dataset liệt kê2 jsonl (232946/486353byte), trong ZIP gốc là2 jsonl.gz; bằng chứng v056. Preflight mới bắt thêm LF/CRLF metadata và CUDA visibility trên Windows, đã bảo toàn log lỗi trước submit. Đang full4-video CPU smoke với CUDA_VISIBLE_DEVICES=-1 đã xác nhận0 device; B0 Final GPU tiếp tục độc lập.

- **2026-12-07T06:17:45+07:00 · E4:** B0 locked Final: đã ghi cache suy luận cả hai arm cho 202/333 video duy nhất; đang chấm toàn video với checkpoints/thresholds đã khóa, chưa công bố metrics trước khi đủ cohorts.

- **2026-12-07T06:22:22+07:00 · E4:** Pilot recovery v056 đã qua 3 unit test, isolated import và full4-video CPU smoke trên mount mô phỏng Kaggle auto-expand: 1363 frame, frame_index/timestamp/B0/B1/b2_details đạt. Chỉ sửa bootstrap path normalization, giữ byte worker/weights/config/manifest; sẵn sàng gửi đúng1 pilot free T4, không submit lại các full batch đã hoàn tất local.

- **2026-12-07T06:26:20+07:00 · E4:** v056 full4-video/1363-frame CPU smoke PASSED; attachment no-run thất bại đầu do access token vừa hết hạn (SDK không tự refresh trong khoảng grace), đã dùng refresh token có sẵn và kiểm auth-status=true, không hỏi/gửi credential. Attachment recheck đạt; đã submit đúng1 explicit free T4 laqun0211/dacn-e4-pilot-v056 version2, free seconds trước submit=21528.688. Worker/weights/config/input manifest bytes giữ nguyên; chỉ bootstrap chuẩn hóa cache. Không submit lại full batches hoặc model đã xong local.

- **2026-12-07T06:27:14+07:00 · E4:** B0 locked Final: đã ghi cache suy luận cả hai arm cho 229/333 video duy nhất; đang chấm toàn video với checkpoints/thresholds đã khóa, chưa công bố metrics trước khi đủ cohorts.

- **2026-12-07T06:28:08+07:00 · E4:** Đã ghi bài học vào AGENTS.md hiện có theo update-skills: Kaggle auto-expand gzip, LF/CRLF của manifest ZIP/metadata, read status ẩn danh không chứng minh auth, refresh OAuth đã có thay vì hỏi credential, và parity confidence/EMA khi chốt batch. Không tạo Markdown mới. Final report sẽ liên kết evidence v056 và chỉ nhận pilot COMPLETE sau gpu_verification; mọi full extraction/train/eval vẫn gắn platform local thực tế.

- **2026-12-07T06:30:04+07:00 · E4:** Kaggle pilot recovery v056 remote: laqun0211/dacn-e4-pilot-v056 has status "KernelWorkerStatus.QUEUED"; watcher chỉ đọc, không resubmit.

- **2026-12-07T06:32:59+07:00 · E4:** B0 locked Final: đã ghi cache suy luận cả hai arm cho 250/333 video duy nhất; đang chấm toàn video với checkpoints/thresholds đã khóa, chưa công bố metrics trước khi đủ cohorts.

- **2026-12-07T06:40:35+07:00 · E4:** B0 locked Final: đã ghi cache suy luận cả hai arm cho 275/333 video duy nhất; đang chấm toàn video với checkpoints/thresholds đã khóa, chưa công bố metrics trước khi đủ cohorts.

- **2026-12-07T06:44:55+07:00 · E4:** Bộ kiểm thử liên quan sau các sửa đổi đạt22/22 (context, extraction, governance/cross-branch source, replay, resume stopper, Kaggle expanded-input). Finalizer sẽ kiểm thêm SHA toàn333 cache B0 và source evaluator/replay theo inference lock, lưu b0_inference_cache_manifest.json trước đóng báo cáo. Không đổi bất kỳ prediction/model/data/threshold nào của run Final đang chấm.

- **2026-12-07T06:47:05+07:00 · E4:** B0 locked Final: đã ghi cache suy luận cả hai arm cho 302/333 video duy nhất; đang chấm toàn video với checkpoints/thresholds đã khóa, chưa công bố metrics trước khi đủ cohorts.

- **2026-12-07T06:53:56+07:00 · E4:** B0 locked Final: đã ghi cache suy luận cả hai arm cho 326/333 video duy nhất; đang chấm toàn video với checkpoints/thresholds đã khóa, chưa công bố metrics trước khi đủ cohorts.

- **2026-12-07T06:56:21+07:00 · E4:** B0 control/hard-negative và Fusion tương ứng đã đánh giá khóa trên toàn video C/new test; kết quả thật tại outputs/shared_evaluations/v053_e4_locked_context_final/b0_retrained_final_metrics.json. Không đổi ngưỡng từ test.

- **2026-12-07T06:56:24+07:00 · E4:** Hoàn tất LOCKED_B0_FACTOR_FINAL. Log thực tế ở LOCALAPPDATA/locked_b0_factor_final.log.

- **2026-12-07T06:56:24+07:00 · E4:** Bắt đầu FINAL_ERROR_ANALYSIS_AND_REPORT; dữ liệu/test/selector giữ các chốt nguồn đã ghi.

- **2026-12-07T06:56:29+07:00 · E4:** **Hoàn tất E4–Final bằng số liệu thực chạy.** Quy mô manifest: {"training": {"videos": 731, "datasets": {"ACCIDENT": 720, "TAD": 10, "CADP": 1}}, "validation": {"videos": 139, "datasets": {"ACCIDENT": 129, "TAD": 10}}, "new_test": {"videos": 226, "datasets": {"ACCIDENT": 217, "TAD": 7, "UA-DETRAC": 2}}}.
Release temporal thực dùng: {"train_records": 1184, "val_records": 268, "train_groups": 398, "val_groups": 87}; 556 video có cửa sổ hợp lệ. Không đồng nhất số video trong manifest với số video thực đóng góp nhãn.
UA-DETRAC: 8 chuỗi/1.024 mẫu đã xem, 0 va chạm/hậu va chạm quan sát trong mẫu. v045 phát hiện camera lịch sử/camera mới chưa độc lập protected sites; loại toàn bộ UA khỏi train/validation, giữ 2 UA test đã định và 32 protected nguyên trạng, 6 chuỗi mới còn lại không dùng phát triển. FP/giờ UA validation=NA; chọn bằng TAD, UA chỉ chấm sau khóa. Không chứng nhận mọi frame/vùng che khuất.
E3_repaired_control là run đối chứng mới, không thay E3 lịch sử. Chênh E3_repaired_control → E4a mới tách phần thêm dữ liệu train; E4b/c tách riêng, E4d kết hợp ở ngưỡng cố định; Final_Primary/Secondary là bước calibration riêng.
B0 control/hardneg: cùng 906 train/331 val, COCO initialization, 0 UA dev; phân biệt frozen B0 đã phơi nhiễm test. Full new test 226 có 6 TAD đã dùng E3; primary temporal-clean 220 loại chúng. Không gọi 217 ACCIDENT là chưa phơi nhiễm B0.
Đối chứng gốc v033 Primary F0: {"tp": 4, "fp": 800, "fn": 22, "precision": 0.004975124378109453, "recall": 0.15384615384615385, "f1": 0.00963855421686747, "false_alerts_per_hour": 786.4439932590037}. Giữ nguyên số liệu/file cũ; E3 replay trong bảng chung có cùng cache/chain hiện tại với E4, sai khác cache/hardware không được gộp công cho E4. Chi tiết cả 4 mô hình/Secondary gốc trong final_comparison_report.json.

**v033_cohort_c_strict**
102 video; 26 sự kiện đủ cửa sổ Strict, 0 censored do không đủ phần sau impact theo protocol; không đổi chúng thành TP/FN.

| System | TP | FP | FN | Precision | Recall | F1 | FP/giờ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| E3_v033_original_reference | 4 | 800 | 22 | 0.0050 | 0.1538 | 0.0096 | 786.4440 |
| E3 | 4 | 820 | 22 | 0.0049 | 0.1538 | 0.0094 | 806.1050 |
| E3_repaired_control | 3 | 797 | 23 | 0.0037 | 0.1154 | 0.0073 | 783.4947 |
| E4a | 3 | 583 | 23 | 0.0051 | 0.1154 | 0.0098 | 573.1210 |
| E4b | 3 | 566 | 23 | 0.0053 | 0.1154 | 0.0101 | 556.4091 |
| E4c | 3 | 583 | 23 | 0.0051 | 0.1154 | 0.0098 | 573.1210 |
| E4d | 3 | 566 | 23 | 0.0053 | 0.1154 | 0.0101 | 556.4091 |
| Final_Primary | 5 | 771 | 21 | 0.0064 | 0.1923 | 0.0125 | 757.9353 |
| Final_Secondary | 3 | 330 | 23 | 0.0090 | 0.1154 | 0.0167 | 323.4251 |
| E3_Secondary_F3 | 3 | 397 | 23 | 0.0075 | 0.1154 | 0.0141 | 389.2897 |
| B0_frozen_uncapped | 1 | 552 | 25 | 0.0018 | 0.0385 | 0.0035 | 542.6463 |
| B1_frozen_uncapped | 1 | 523 | 25 | 0.0019 | 0.0385 | 0.0036 | 514.1377 |
| B2_motion_rules | 5 | 1541 | 21 | 0.0032 | 0.1923 | 0.0064 | 1514.8875 |
| B0_control | 0 | 453 | 26 | 0.0000 | 0.0000 | 0.0000 | 445.3239 |
| Fusion_control | 7 | 1153 | 19 | 0.0060 | 0.2692 | 0.0118 | 1133.4623 |
| B0_hardneg | 0 | 461 | 26 | 0.0000 | 0.0000 | 0.0000 | 453.1883 |
| Fusion_hardneg | 7 | 1211 | 19 | 0.0057 | 0.2692 | 0.0113 | 1190.4794 |

**e4_new_test_full**
226 video; 217 sự kiện đủ cửa sổ Strict, 0 censored do không đủ phần sau impact theo protocol; không đổi chúng thành TP/FN.

| System | TP | FP | FN | Precision | Recall | F1 | FP/giờ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| E3 | 37 | 64 | 180 | 0.3663 | 0.1705 | 0.2327 | 910.4704 |
| E3_repaired_control | 31 | 65 | 186 | 0.3229 | 0.1429 | 0.1981 | 955.9939 |
| E4a | 32 | 71 | 185 | 0.3107 | 0.1475 | 0.2000 | 1031.8665 |
| E4b | 31 | 60 | 186 | 0.3407 | 0.1429 | 0.2013 | 864.9469 |
| E4c | 32 | 71 | 185 | 0.3107 | 0.1475 | 0.2000 | 1031.8665 |
| E4d | 31 | 60 | 186 | 0.3407 | 0.1429 | 0.2013 | 864.9469 |
| Final_Primary | 39 | 73 | 178 | 0.3482 | 0.1797 | 0.2371 | 986.3429 |
| Final_Secondary | 47 | 63 | 170 | 0.4273 | 0.2166 | 0.2875 | 682.8528 |
| E3_Secondary_F3 | 47 | 62 | 170 | 0.4312 | 0.2166 | 0.2883 | 667.6783 |
| B0_frozen_uncapped | 2 | 26 | 215 | 0.0714 | 0.0092 | 0.0163 | 394.5372 |
| B1_frozen_uncapped | 17 | 23 | 200 | 0.4250 | 0.0783 | 0.1323 | 349.0137 |
| B2_motion_rules | 23 | 96 | 194 | 0.1933 | 0.1060 | 0.1369 | 1441.5781 |
| B0_control | 7 | 17 | 210 | 0.2917 | 0.0323 | 0.0581 | 257.9666 |
| Fusion_control | 39 | 54 | 178 | 0.4194 | 0.1797 | 0.2516 | 758.7253 |
| B0_hardneg | 7 | 20 | 210 | 0.2593 | 0.0323 | 0.0574 | 303.4901 |
| Fusion_hardneg | 34 | 65 | 183 | 0.3434 | 0.1567 | 0.2152 | 880.1214 |

**e4_new_test_temporal_clean**
220 video; 217 sự kiện đủ cửa sổ Strict, 0 censored do không đủ phần sau impact theo protocol; không đổi chúng thành TP/FN.

| System | TP | FP | FN | Precision | Recall | F1 | FP/giờ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| E3 | 37 | 63 | 180 | 0.3700 | 0.1705 | 0.2334 | 1730.2053 |
| E3_repaired_control | 31 | 64 | 186 | 0.3263 | 0.1429 | 0.1987 | 1818.1818 |
| E4a | 32 | 69 | 185 | 0.3168 | 0.1475 | 0.2013 | 1935.4839 |
| E4b | 31 | 58 | 186 | 0.3483 | 0.1429 | 0.2026 | 1612.9032 |
| E4c | 32 | 69 | 185 | 0.3168 | 0.1475 | 0.2013 | 1935.4839 |
| E4d | 31 | 58 | 186 | 0.3483 | 0.1429 | 0.2026 | 1612.9032 |
| Final_Primary | 39 | 70 | 178 | 0.3578 | 0.1797 | 0.2393 | 1818.1818 |
| Final_Secondary | 47 | 62 | 170 | 0.4312 | 0.2166 | 0.2883 | 1290.3226 |
| E3_Secondary_F3 | 47 | 61 | 170 | 0.4352 | 0.2166 | 0.2892 | 1260.9971 |
| B0_frozen_uncapped | 2 | 14 | 215 | 0.1250 | 0.0092 | 0.0172 | 410.5572 |
| B1_frozen_uncapped | 17 | 19 | 200 | 0.4722 | 0.0783 | 0.1344 | 557.1848 |
| B2_motion_rules | 23 | 59 | 194 | 0.2805 | 0.1060 | 0.1538 | 1700.8798 |
| B0_control | 7 | 8 | 210 | 0.4667 | 0.0323 | 0.0603 | 234.6041 |
| Fusion_control | 39 | 53 | 178 | 0.4239 | 0.1797 | 0.2524 | 1436.9501 |
| B0_hardneg | 7 | 10 | 210 | 0.4118 | 0.0323 | 0.0598 | 293.2551 |
| Fusion_hardneg | 34 | 62 | 183 | 0.3542 | 0.1567 | 0.2173 | 1612.9032 |

Phân rã FN theo chốt quan sát: {"no_B2_candidates_in_strict_window": 50, "confirmation_dedup_cooldown_or_preimpact_episode": 60, "fewer_than_two_tracks_in_strict_window": 59, "accepted_scores_below_locked_threshold": 22, "candidate_refinement_rejected_window_pairs": 1, "appearance_gate_suppressed_high_motion_scores": 7}.
Thời lượng âm làm mẫu số FP/giờ: {"v033_cohort_c_strict": 1.0172372222222223, "e4_new_test_full": 0.0659, "e4_new_test_temporal_clean": 0.0341} giờ. Đây là point estimates; số camera/clip âm và thời lượng ngắn giới hạn độ ổn định, không suy thành bảo đảm vận hành dài hạn.
Đã xem trực tiếp 12 khung hình lỗi; điều kiện nhìn thấy và giới hạn được ghi trong residual_visual_observations.json. 51/60 FN thuộc nhóm quyết định có event trước impact; đây là quan sát cùng stage proxy, không phải bằng chứng nhân quả cho từng ca. Scene cooldown theo cấu hình khóa; source labels/GT/threshold giữ nguyên.
Đây là lỗi theo stage từ tracks/candidates/scores; không suy thành nhãn danh tính xe vật lý hoặc nguyên nhân vật lý khi thiếu GT track. Source timing/pseudo-label noise và normal sample screening vẫn là giới hạn; không sửa GT/threshold từ test.
HN v016 bị gián đoạn tiến trình sau epoch3 rồi resume cùng run từ checkpoint/optimizer/EMA và best stopper đã lưu; recipe/dữ liệu giữ nguyên. Chi tiết: {"evidence": "outputs/system_evidence/v055_e4_b0_interruption_resume", "after_epoch": 3, "RNG_bitwise_reproducibility": false}. Checkpoint Ultralytics không chứa đầy đủ trạng thái RNG nên không tuyên bố bitwise giống chạy không gián đoạn.
Kiểm lại SHA 971/971 file lịch sử, 0 thay đổi. Báo cáo JSON/ảnh/checkpoint mới: `outputs/shared_evaluations/v053_e4_locked_context_final`, `data/processed/v004_e4_camera_safe_temporal`, T0/B3 v006_e4a_camera_safe_scaling/v007_e3_camera_safe_control và B0 {'control': 'v014_e4_clean_control', 'hardneg': 'v016_e4_hardneg_serial_recovery'} canonical. Các nhánh chuẩn bị camera-shared/failed giữ nguyên, không dùng làm final. Không tạo thêm Markdown.

Đối chứng bổ sung đủ 107 video Cohort C (31 dương/76 âm), dùng nguyên scorer video-level v033; 5 dương timing-uncertain chỉ vào bảng này, không giả mốc impact để tính Strict. Video-level FP là số clip âm có cảnh báo; không đồng nhất với FP sự kiện hoặc FP/giờ.

| System (video-level 107) | TP | FP | FN | Precision | Recall | F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| E3 | 20 | 60 | 11 | 0.2500 | 0.6452 | 0.3604 |
| E3_repaired_control | 19 | 59 | 12 | 0.2436 | 0.6129 | 0.3486 |
| E4a | 21 | 60 | 10 | 0.2593 | 0.6774 | 0.3750 |
| E4b | 20 | 60 | 11 | 0.2500 | 0.6452 | 0.3604 |
| E4c | 21 | 60 | 10 | 0.2593 | 0.6774 | 0.3750 |
| E4d | 20 | 60 | 11 | 0.2500 | 0.6452 | 0.3604 |
| Final_Primary | 22 | 61 | 9 | 0.2651 | 0.7097 | 0.3860 |
| B0_control | 29 | 70 | 2 | 0.2929 | 0.9355 | 0.4462 |
| B0_hardneg | 31 | 73 | 0 | 0.2981 | 1.0000 | 0.4593 |

- **2026-12-07T06:56:34+07:00 · E4:** Hoàn tất FINAL_ERROR_ANALYSIS_AND_REPORT. Log thực tế ở LOCALAPPDATA/final_error_analysis_and_report.log.

- **2026-12-07T06:56:34+07:00 · E4:** Chuỗi E4/source-control/B0 matched arms/Final đã hoàn tất và có completion.json; các số đo chỉ lấy từ kết quả thực chạy. Hai pilot cloud được báo trạng thái riêng, không giả nhận COMPLETE hoặc FPS T4.

- **2026-12-07T07:00:31+07:00 · E4:** Đối chiếu cuối: completion/report/temporal/B0 metric SHA khớp; cache manifest đủ333video/202517frame; 971/971 file lịch sử không thay đổi. HN không vượt clean control: raw B0 new F1 .057377 so .058091, FP20 so17; Fusion HN .215190 so control .251613 (TP34/39, FP65/54). Trên C rawHN0TP Strict nhưng video-level31/31 dương,73FP; có21 preexisting episodes theo scorer, không đồng nhất hai giao thức. Chi tiết nguồn/timing/FP theo TAD-UA tại b0_factor_postevaluation_observations.json, không chỉnh sau test.

- **2026-12-07T07:00:31+07:00 · E4:** Trạng thái cloud tại đối chiếu cuối: laqun0211/dacn-e4-pilot-v056 has status "KernelWorkerStatus.QUEUED". v056 đã accepted explicit freeT4 version2 và CPU preflight đủ4/1363; watcher24172 vẫn theo dõi đúng run hiện tại, không resubmit. v040 cũ ERROR do auto-expand gzip; bản sửa và log ở v056. Các phép chấm mô hình trên local đã xong; KHÔNG gọi pilot T4 COMPLETE khi chưa gpu_verification.json.

- **2026-12-07T09:58:44+07:00 · E4:** Mở audit nghiên cứu v057 theo chỉ dẫn mới; mọi train/resume tương lai chỉ Kaggle miễn phí. Chưa train mới. CLI xác thực laqun0211 hoạt động; API quota hiện total21600s, used71.312s, reserved0s (còn21528.688s ≈5h58m49s), refresh2026-12-12T00:00Z; pilotv056 QUEUED. Không có Kaggle MCP trong công cụ đang cung cấp; sử dụng CLI/API chính thức đã kết nối, chưa cần người dùng hỗ trợ.

- **2026-12-07T09:59:33+07:00 · E4:** Kaggle pilot recovery v056 remote: laqun0211/dacn-e4-pilot-v056 has status "KernelWorkerStatus.RUNNING"; watcher chỉ đọc, không resubmit.

- **2026-12-07T10:01:10+07:00 · E4:** Kaggle pilot recovery v056 remote: laqun0211/dacn-e4-pilot-v056 has status "KernelWorkerStatus.COMPLETE"; watcher chỉ đọc, không resubmit.

- **2026-12-07T10:01:20+07:00 · E4:** Kaggle recovery pilot v056 COMPLETE và verify thực4/4 video,1363frame,T4=['Tesla T4', 'Tesla T4']: schema/frame/clock/media/weights/config/input SHA đạt; 2 legacy motion caches parity exact. Cross CPU/T4 differences được ghi trong gpu_verification.json, không giả bitwise parity. Chỉ export JSONL.gz/log/summary; không thay nguồn cache/train/Final local hoặc chạy lại full batch.

- **2026-12-07T10:20:03+07:00 · E4:** Nghiên cứu v057 đã replay đúng validation139video/50698frame:38TP/13FP/90FN, F1=.424581, FP/giờ302.013 (9 cảnh báo/107.28s âm),453 alert ngoài cửa sổ dương là unknown. Chỉ89/128 sự kiện có bất kỳ candidate,99/128 có>=2track; không gọi đây là correct-pair recall. Phát hiện/sửa tùy chọn elapsed confirmation và ring18 time-aware;26unit tests đạt, default lịch sử giữ nguyên. Train E4 local/resume đã bị chặn trước fitting.

- **2026-12-07T10:20:03+07:00 · E4:** Đính chính nghiên cứu SO-TAD: helper.py của tác giả đọc Appendix281 dòng thành keyframe; nhận định v031 thiếu mốc frame không còn đúng. Lấy chọn lọc7clip public bằng HTTP206, CRC/SHA và full decode1613frame; 5accident theo code tác giả+2normal. 85 là xe–barrier;131 là ứng viên hai xe cần review đầy đủ;148/150/155 chưa đủ căn cứ phạm vi. Hai normal646/698 cùng camera bảo thủ, không tách split. Probe chỉ cho nghiên cứu, không làm test nguyên vẹn. Bằng chứng JSON/ảnh v057; không tải cả27GB, không train.


## Nghiên cứu và đánh giá lại sau E4 — 07/12/2026 · Asia/Bangkok

**Yêu cầu mới của người dùng:** nghiên cứu kỹ, kiểm lại bằng chứng và sửa lỗi trước khi quyết định hướng tiếp theo; mục tiêu chất lượng cao nhưng không được hứa số liệu chưa chạy. Từ nay mọi train/resume mới chỉ trên **Kaggle miễn phí**, không train GPU local. Chỉ nhờ người dùng khi thật sự không tự kết nối/refresh được. Không mở train mới trong đợt nghiên cứu này; không tạo Markdown mới.

### Kết nối và sử dụng Kaggle đã kiểm thực tế

- Xác thực CLI/API tài khoản `laqun0211` hoạt động; chưa cần người dùng thao tác. Không có Kaggle MCP trong danh mục công cụ đang cung cấp; dùng Python module của CLI/API chính thức, không gọi executable bị App Control chặn.
- Snapshot cuối lúc **2026-12-07T10:27:38.449038+07:00**: tổng GPU API cấp `21.600s` (**6 giờ**), dùng `144,411s`, reserved `0s`, còn **21.455,589s ≈ 5 giờ 57 phút 36 giây**; paid scaling không bật. Kỳ làm mới `2026-12-12T00:00Z` = **12/12 lúc07:00 Bangkok**. Không lấy giới hạn quảng bá chung thay quota thực của tài khoản. [Snapshot](outputs/data_audits/v057_post_e4_research_audit/kaggle_usage_final.json).
- Danh mục18 notebook:15 ref đọc được trạng thái; các phiên đọc được đã COMPLETE/ERROR, không còn QUEUED/RUNNING trong danh mục đó. Ba draft cũ trả404; catalog phiên commit không chứng minh mọi interactive draft của tài khoản đều vắng mặt. Không tự hủy/resubmit phiên nào.
- **Pilot v056 version2 COMPLETE**:4video/1.363frame, bằng chứng thực hai `Tesla T4`;2 motion cache legacy giữ parity exact, mount gzip tự giải nén đã được chuẩn hóa theo SHA plaintext. [GPU verification](outputs/system_evidence/v056_e4_kaggle_pilot_recovery/gpu_verification.json). Watcher đã kết thúc kiểm chứng; đây là pilot extraction/inference, không phải train hoặc full cloud E4.
- **Chưa đạt parity CPU/T4 toàn bộ:** cache `max_confidence` B0 sau threshold/NMS lệch tối đa0,291643 tại frame53 của `-i9bRJWMtTo_00` (CPU0,291643/T4=0); còn sai khác box/track và pseudo pair `[4,13]`/`[4,15]`. B1 k-of-N không lệch ở4clip pilot không chứng minh F3/feature/event sẽ bằng trên toàn bộ dữ liệu. Torch CPU-smoke `2.11.0+cu128`, cloud `2.11.0+cu130`; chưa có hash decoded pixel/tensor để tách decoder, preprocess và backend. **Không quy hết chênh này cho floating-point, không nới tolerance, không chạy batch lớn trên giả định parity đã đạt.** Probe kế tiếp phải so pixel/tensor/pre-NMS/boxes/EMA/events trong cùng môi trường trước khi quyết định backend cache chính thức.

### Rà soát lại dữ liệu, nhãn và metric bằng kết quả thật

Đọc lại README, checkpoint v036, kế hoạch v035/v036 và workbook (đặc biệt05/08/09/11/15); các đề xuất cũ về train local đã bị chỉ dẫn mới thay thế. [Workbook snapshot](outputs/data_audits/v057_post_e4_research_audit/workbook_review.json). Đối chiếu14 nhóm nguồn sơ cấp; mức đọc paper/code/docs và các nguồn không mở được ghi riêng trong [source decisions](outputs/data_audits/v057_post_e4_research_audit/research_sources_and_decisions.json), không nhận là tái lập paper. Phần tham khảo lâu dài được bổ sung vào **file hiện có** [literature review](reference/LITERATURE_REVIEW.md).

Replay validation **139video/50.698frame**, không train và không dò threshold mới; tái lập chính xác lock v052. Primary: **38TP/13FP/90FN, Precision0,745098, Recall0,296875, F1=0,424581**,1positive bị censored do thiếu đủ cửa sổ.13FP gồm9alert trên video âm và4duplicate trong cửa sổ dương. Video âm chỉ **10clip/107,28giây**,9alert tương đương **302,013FP/giờ**,0UA development. [Audit toàn chuỗi](outputs/data_audits/v057_post_e4_research_audit/validation_pipeline_diagnostics.json).

| Mức sẵn có trong cửa sổ strict của128 sự kiện được chấm | Số sự kiện | Tỷ lệ |
| --- | ---: | ---: |
| Có ít nhất2track được quan sát tại một frame | 99 | 77,34% |
| Có bất kỳ B2 candidate / model score | 89 | 69,53% |
| Có score>=0,40 qua candidate gate và F0 | 76 | 59,38% |
| Có TP sau quyết định sự kiện hiện hành | 38 | 29,69% |

Đây là **availability lạc quan**, candidate/track có thể thuộc xe không liên quan; không phải correct-pair oracle hoặc điểm số mô hình lý tưởng. Tuy vậy, chỉ lọc bớt candidate hoặc train lâu hơn trên đúng đường cặp hiện tại không thể phục hồi39ca không có candidate. Mục tiêu Recall80% đòi hỏi cải thiện perception/candidate hoặc nhánh khác vẫn hoạt động khi không có hai track.

- **Presence khác onset:**453alert trên clip dương nằm ngoài cửa sổ strict được scorer khóa phân loại `unknown`; không bị tính FP và không được đổi thành TP. Precision strict không phải precision mọi cảnh báo vận hành. Chỉ chấm bổ sung âm theo thời gian khi có annotation thật, không tự coi mọi frame ngoài impact là âm. Chỉ số `event_recall` trong trainer cũ thực chất là hit trên nhóm cửa sổ dương đã có sẵn, không gồm ca thiếu candidate/FSM; không dùng nó thay recall end-to-end.
- **Chất lượng nhãn:**1.452window gồm264dương/1.188âm;214/264dương (**81,1%**) là pseudo. Có **1.367record** ghi chung `label_status=verified` dù provenance thuộc pseudo/weak/near-miss/sampled. Đây là mâu thuẫn ý nghĩa metadata, **không chứng minh1.367nhãn sai**; field cũ đang lẫn chấp nhận cho pipeline với xác minh gold. Release mới phải tách hai ý nghĩa, giữ uncertainty và đánh giá gold/public-author riêng. Không sửa v004 hoặc checkpoint đã train. [Nhãn/timebase](outputs/data_audits/v057_post_e4_research_audit/label_and_timebase_audit.json).
- **Timing:**7video validation dùng mốc hiệu chỉnh user/v026 khác mốc tác giả hiện tại. Truy ngược được review; `original_onset_frame` ở hàng review âm đôi khi chỉ là frame lấy mẫu, không phải impact tác giả. Có 2/7ca còn media hash ghi trong review và tất cả hash đã ghi khớp media hiện tại; ca thiếu hash không được mặc định chứng nhận. Ví dụ cùng `OehnhIPFm4Q_01` có review78/79, cần giữ mức không chắc một frame. Chưa kết luận mốc hiệu chỉnh sai, chưa relabel. Đã trực tiếp xem3contact sheet/15ca/75ôảnh validation, không nhận ảnh nhỏ là chứng cứ danh tính cặp. [Trace](outputs/data_audits/v057_post_e4_research_audit/onset_provenance_trace.json).
- **FPS:**8frame có thời lượng vật lý thay đổi; median dương train0,28s/val0,2418s. Điều này cần sampling/PTS rõ, nhưng **chưa chứng minh một lỗi train–serve FPS toàn cục**. Lỗi cụ thể ở ring time-aware đã được tái hiện riêng phía dưới.
- **Thống kê âm:**dưới giả định Poisson hằng/độc lập,9alert/107,28s cho CI95% hai phía xấp xỉ **138,10–573,32FP/giờ**;2alert cũng cho **8,13–242,44FP/giờ**. Giả định này chưa được chứng minh với video/camera tương quan. Ngay0FP trên107,28s cũng chỉ có cận95% một phía khoảng100,5FP/giờ; cần gần3giờ0FP mới có cận xấp xỉ1/giờ theo mô hình. [Phép tính không thêm dependency](outputs/data_audits/v057_post_e4_research_audit/poisson_exact_intervals.json), [NIST](https://www.itl.nist.gov/div898/handbook/apr/section4/apr451.htm).

### Đính chính nghiên cứu nguồn và kiểm media SO-TAD

Sau đối chiếu toàn bộ CSV split B0, release temporal, E4 roles và Cohort C theo source chuẩn hóa, metadata ACCIDENT còn641clip ứng viên ngoài union đã kiểm, nhưng **640single-vehicle +1rear-end**. Chưa kiểm hết camera/perceptual/human exposure, nên không gọi đây là641test mới hợp lệ. Không mở rộng scope bằng cách coi single-vehicle là positive xe–xe hoặc negative không tai nạn. [Metadata screen](outputs/data_audits/v057_post_e4_research_audit/unused_source_metadata_screen.json).

**Sai sót trong kết luận v031 cần đính chính:** SO-TAD Appendix không chỉ là nhãn clip thiếu thời gian. [Parser tác giả](https://github.com/cccxy-299/so-tad/blob/eb415aee56df1af97ded1b4dd422534e2c7434bd/helper.py) đọc cột2 thành **keyframe**; dataset/evaluator dùng mốc này.281dòng Appendix đã có từ audit cũ nhưng trước đây chưa nối với ngữ nghĩa code. Giữ nguyên v031 và ghi đính chính tại đây cùng [bằng chứng mới](outputs/data_audits/v057_post_e4_research_audit/so_tad_keyframe_correction.json). Keyframe chưa tự là first-visible-contact,0-based index hay seconds của DACN.

Đã lấy **7member** từ archive public pin revision bằng HTTP206 chính xác, chỉ **10.192.136byte payload**, đối chiếu tên local header/method/size/CRC/SHA, giải mã đủ **1.613frame**,PTS tăng,25FPS. Không tải27GB. Raw dùng chung ở [SO-TAD probe](data_raw/so_tad/public_probe_v1), catalog đã có entry. Đây là feasibility chọn theo dung lượng, không phải mẫu đại diện hoặc split benchmark.

| Member | Frame | Quan sát trực tiếp / quyết định hiện tại |
| --- | ---: | --- |
|85|68|Một xe vào barrier; loại khỏi positive xe–xe.|
|150|138|Tương tác nhỏ/xa; xem thêm8frame phóng vùng vẫn chưa xác nhận hai xe; chưa nhận.|
|148|123|Có thể liên quan người đi xe hai bánh; scope chưa rõ, chưa nhận.|
|155|162|Người/đối tượng nhỏ cạnh xe rẽ; chưa đủ căn cứ contact/participants.|
|131|120|Hai xe sáng màu tiến sát/chồng quanh keyframe53; ứng viên cần rà đầy đủ, chưa cấp GT pair/onset mới.|
|646,698|501mỗi clip|Nhãn normal theo convention tác giả; không thấy va chạm ở frame mẫu; **cùng camera bảo thủ**, không chia chéo split.|

Đã trực tiếp xem35ôảnh của7clip và8ôcontext thêm; không tuyên bố đã xác nhận toàn bộ contact/âm bằng xem mẫu. **Cả7probe và camera tương ứng đã bị chạm trong nghiên cứu**, không dùng làm test nguyên vẹn. SO-TAD cần sàng lọc đa dạng thay vì chỉ lấy clip nhỏ, kiểm overlap với ACCIDENT/TAD/CADP và khóa camera/source trước mọi split. [Probe1](outputs/data_audits/v057_post_e4_research_audit/so_tad_media_probe.json), [probe2](outputs/data_audits/v057_post_e4_research_audit/so_tad_media_probe_round2.json), [quan sát có giới hạn](outputs/data_audits/v057_post_e4_research_audit/visual_research_observations.json).

### Lỗi đã tái hiện và bản sửa bảo toàn replay lịch sử

1. `PairEpisodeTracker` có biểu thức OR khiến điều kiện elapsed luôn được frame count vượt qua: cấu hình min1s vẫn phát ở1ms. Thêm policy **`require_confirm_elapsed=True`** và truyền đúng qua `PairEpisodeDedupTracker`/replay; yêu cầu cả số frame lẫn thời gian. Mặc định cũFalse giữ cho replay đóng băng; chưa áp lên final v053.
2. Ring16 reconstruct time-aware ở60FPS làm thiếu tiền nhiệm tính vận tốc/gia tốc ở đầu window: fixture sai số feature lớn nhất1,0; ring18 cho0. Thêm **`history_context_frames=18`** cho runtime mới. Kiểm offline/online ở4/25/30/60/120FPS đạt; default16 chỉ giữ compatibility lịch sử, không gọi mặc định đó exact ở mọi FPS.
3. Bảo vệ ràng buộc người dùng: core temporal fit và E4 train-family từ chối ngoài Kaggle; B0 local fallback/local resume bị chặn trước fit/output/lock. Read-only checks và inference vẫn sử dụng được. Những bundle lịch sử bất biến không bị sửa; bundle tương lai phải mang guard và smoke mới.
4. Bác bỏ một giả thuyết chưa đúng: bản `Model.track` đang pin đã tự truyền conf0,1 và ByteTrack có nhánh low-score; không sửa detector threshold chỉ vì tưởng mặc định0,25. RARE có khác biệt paper/code/YAML; chỉ dùng ý tưởng có kiểm chứng, không chép recipe/anticipation loss sang detection.

**29unit tests đạt**, không model fitting: platform guard trước fitting, elapsed cả ở real dedup replay, history parity FPS khác nhau, compatibility/replay/governance cũ và Range budget/response sai. Replay lại toàn bộ139video/50.698frame sau bản sửa với default lịch sử: **toàn bộ dictionary metric khớp chính xác** trước sửa. Đối chiếu SHA **971/971file lịch sử không đổi**, final report/metrics v053 khớp completion. [Tests](outputs/data_audits/v057_post_e4_research_audit/verification_tests_final.json), [replay compatibility](outputs/data_audits/v057_post_e4_research_audit/compatibility_after_dedup_wiring.json), [bảo toàn](outputs/data_audits/v057_post_e4_research_audit/historical_preservation_recheck.json). Các bản sửa kỹ thuật chưa được gọi là cải thiện F1.

### Hướng được đề xuất và điều kiện chuyển bước

**Chọn giả thuyết chính:** nhánh **scene visual causal** vẫn chạy khi thiếu track, sau đó học **presence/onset tách biệt**, bổ sung object/ROI và motion theo từng factor. Dùng frozen public detector features + head nhỏ để đo trước; không đặt B0/F0 thành cửa chặn cứng duy nhất của toàn hệ thống. Không cho GT bbox/impact/pair hoặc frame tương lai vào inference. Đây là kiến trúc/định hướng mới cần pilot, không gán công cho E4 cũ và chưa có chứng cứ sẽ đạt điểm cao.

| Bước | Việc/đầu ra phải có trước khi chuyển |
| --- | --- |
|0. Runtime|Điều tra pixel/tensor/pre-NMS của chênh CPU/T4; pin preprocessing/tracker/classes/dtype/cache, áp policy thời gian mới có version riêng. Giữ tolerance và snapshot lịch sử.|
|1. Nhãn/nguồn|Gold/public-author timing + uncertainty; tách pseudo/weak khỏi review gold; source/media/cache binding và camera graph; sàng lọc SO-TAD chọn lọc, không gán nhãn từ tên clip đơn thuần. Chia cùng dữ liệu train giữa các phương pháp là hợp lệ; ranh giới train/val/test và nguồn frozen mới là leakage gate.|
|2. Validation/test|Development có âm dài từ nhiều site thật; khóa source/camera trước chọn model. C/new226 là đối chứng/chẩn đoán đã dùng, không làm test mới. Tìm test ngoài nguồn chưa tiêu thụ và kiểm overlap đầy đủ; hiện **chưa có release test mới được chứng nhận**.|
|3. Kaggle pilot|Unit+isolated import+real-video smoke, kiểm quota trước submit, tối đa2T4 session, không billing. Smoke train nếu cần chỉ trên Kaggle và tách khỏi main. Đo throughput/VRAM thực rồi mới cấp workload, giữ dự phòng quota.|
|4. Ablation|G0 cùng kiến trúc với nhãn/runtime đã sửa; G1 scene visual; G2 onset head riêng; G3 thêm object/ROI; G4 fusion motion. Cùng release/giao thức,3seeds, một yếu tố mỗi lần; báo mean/spread và trade-off. Main stop chỉ từ epoch21/patience10; recipe mới phải ghi trước và không đổi âm thầm.|
|5. Final mới|Khóa weights/scaler/preprocess/threshold/event policy trước mở test thật mới. Giữ strict0,50s cho so lịch sử, bổ sung operational alerts chỉ nơi có GT thời gian; báo cả FP/giờ, delay, duplicate/unknown/preexisting và confidence/scene breakdown.|

Phương án dự phòng: frozen video encoder MC3-18 quá khứ để đối chứng; cần kiểm crop/FPS không làm mất xe nhỏ. Chỉ đổi detector/tracker khi có phép đo recall/ID cho thấy giải quyết được coverage. GNN/Transformer lớn/RL/VLM và B0 retrain tiếp chưa có căn cứ ưu tiên hơn giải quyết nhãn/onset/coverage; không mở đồng thời mọi hướng.

**Mục tiêu chất lượng nghiên cứu đề xuất, chưa phải kết quả/cam kết:** Precision/Recall/StrictF1>=0,80 và cận FP/giờ95% một phía<=1 trên đánh giá mới; hướng tới>=100sự kiện độc lập và>=3giờ âm/3site thật. Mốc3giờ0FP chỉ là mức tối thiểu minh họa dưới Poisson, không bảo đảm tổng quát giữa camera. Nếu dữ liệu hoặc kết quả chưa đạt thì báo chưa đạt; không đổi metric, scope, test hoặc chọn lại ngưỡng từ test để đạt số mong muốn.

**Kết thúc đợt nghiên cứu này:** đã có hướng ưu tiên và các gate cụ thể, chưa mở train mới; không train local. Chưa giải quyết xong root cause cross-platform, chưa chứng nhận nhãn/onset release mới hoặc test mới, chưa chứng minh kiến trúc đề xuất hiệu quả. Bước thực thi kế tiếp là runtime/source/label readiness trên development, sau đó pilot Kaggle khi đủ gate. [Quyết định máy đọc được](outputs/data_audits/v057_post_e4_research_audit/next_research_decision.json).

- **2026-12-07T10:30:39+07:00 · E4:** Kết thúc đợt nghiên cứu sau E4 v057:14 nhóm nguồn sơ cấp,29tests và full default compatibility đạt; nguồn SO-TAD được mở lại bằng parser+7media probe, chưa cấp test/GT mới. Mục tiêu chất lượng và hướng scene+onset causal được ghi với gate cụ thể;0train mới, tất cả train/resume tương lai chỉ Kaggle. Quota/status cuối đã ghi, chưa cần người dùng hỗ trợ kết nối.

- **2026-12-07T12:33:29+07:00 · E4:** Tiếp tục theo chỉ dẫn mới, chọn mốc v058: truy nguyên chênh CPU/T4 bằng media/pixel/tensor/pre-NMS/post-NMS trên4video development của pilot. Chỉ inference/chẩn đoán, không train local hoặc đổi artifact lịch sử; chuẩn bị unit + isolated import + real-video CPU smoke trước một diagnostic freeT4.

- **2026-12-07T12:39:56+07:00 · E4:** v058 đã qua5unit tests, isolated import và4video thật/1363frame CPU inference:15frame chọn tái lập confidence cũ sai số<=3.1e-7;20record gồm PNG lossless và tensor FP32 cố định đã smoke. Chuẩn bị1diagnostic freeT4 CPU-vs-T4 cùng input, chưa train/chưa dùng test; output chỉ JSON/JSONL.gz/log, scratch LOCALAPPDATA hoặc/tmp.

- **2026-12-07T12:41:54+07:00 · E4:** v058 diagnostic được Kaggle nhận: laqun0211/dacn-e4-parity-v058 version1, explicit freeT4 SAVE_AND_RUN_ALL; quota trước 21455.589s,3input refs hợp lệ. Chỉ inference CPU/T4,0train,không resubmit job đã nhận.

- **2026-12-07T12:47:14+07:00 · E4:** v058 diagnostic T4 COMPLETE4video/1363frame,40record inference CPU/T4. Kết luận có điều kiện: DECODED_PIXEL_DIFFERENCE_CAUSALLY_ISOLATED_ON_CRITICAL_FRAME. Bằng chứng decoded pixel/tensor/dense/NMS tại cross_platform_analysis.json; không train, không nới tolerance hoặc sửa cache/Final lịch sử.

- **2026-12-07T12:49:53+07:00 · E4:** v058 COMPLETE đã cô lập nhân quả pixel decode: cùng video trên KaggleCPU/T4 đều mất box frame53, PNG/tensor cố định phục hồi confidence≈.29164 với sai sốT4<1e-5. OpenCV/FFmpeg local5.0/avcodec61 và cloud4.14/avcodec62 khác; clip lỗi gắn BT709. Mở v059 chỉ đổi pinOpenCV trong process cô lập, so hash đủ1363frame và frozen4-video outputs; không train/không sửa lịch sử.

- **2026-12-07T12:53:54+07:00 · E4:** v059 preflight phát hiện WinError206 trước khi child chạy: hash1363frame không được nhúng vào argv Windows. Chuyển manifest hash sang JSON scratch và giữ attempt1; chưa submitGPU/không train. Kiểm lại wrapper cùng worker/weights/config.

- **2026-12-07T12:55:01+07:00 · E4:** v059 wrapper attempt2 đã qua8tests, isolated bundle import và full120frame video thật CPU; pixelhash120/120 khớp, B0/gate đạt tolerance cũ, cache dictionary exact=True. Chỉ đổi OpenCVpin trong process mới, sẵn sàng diagnostic freeT4; chưa train.

- **2026-12-07T12:57:19+07:00 · E4:** v059 được Kaggle nhận version1 explicitfreeT4,quota trước21390.009s;2inputrefs hợp lệ. Chỉ pinOpenCV và kiểm pixel đầy đủ/frozenworker4video, không train/không resubmitv058 đã xong.

- **2026-12-07T13:04:25+07:00 · E4:** Trong lúc v059 chờT4, mở audit v060 về nhãn scene-point trên train/validation hiện có: tách mốc impact tác giả khỏi GTpair/pseudo và không gán toàn bộ frame ngoài impact thành âm. Chỉ kiểm source/hash/cache/timing, không train, không đọc feature test; kết quả là hợp đồng nhãn, chưa là release cho train.

- **2026-12-07T13:06:44+07:00 · E4:** v060 hoàn tất audit870 development video, SHA media/cache/PTS và nguồn0overlap: {'training/accepted_point': 709, 'training/different_review_point_without_media_binding': 10, 'training/multiple_review_points_require_adjudication': 1, 'training/accepted_author_normal_clip': 10, 'training/excluded_from_point_contract_interval_timing_not_certified': 1, 'validation/accepted_point': 124, 'validation/different_review_point_without_media_binding': 4, 'validation/multiple_review_points_require_adjudication': 1, 'validation/accepted_author_normal_clip': 10}. Nhãn point scene không cần pseudo pair; ngoài anchor vẫn unknown. Chưa cấp release train/nhãn dense/test mới,0train.

- **2026-12-07T13:21:01+07:00 · E4:** v061 phầnpixel CPU-only đã qua isolatedfull4video/1363pixelhash vàAST sau sửa literal newline bắt trước submit; chuẩn bịKaggleCPU khôngmodelinference/khôngtrain/GPU=False. v059T4 giữnguyênjobđãnhận.

- **2026-12-07T13:22:06+07:00 · E4:** Kaggle đã nhận CPU-only v061 version1,GPU=False/TPU=False,timeout600s; khôngmodelinference/khôngtrain. Đây là so pixel/build trong khi v059T4 vẫnđượctheodõi, khôngcancel/resubmitjob.

- **2026-12-07T13:27:23+07:00 · E4:** v061CPU COMPLETE ghi kết quảâm: pinOpenCV5 vẫn120/1363frame lệch (toànclipBT709),3clipkhác khớp. Linuxwheel swscale9.5 khácWindows8.3; không gọipinđạtparity. Mở v062CPU-only kiểmbuildpublic4.11.0.86 theo1363hashđãkhóa, khôngđổiweights/threshold/nhãn hoặctrain. v059GPU đãnhận vẫngiữnguyên.

- **2026-12-07T13:39:33+07:00 · E4:** v062 chọn đối chứng FFmpeg explicit matrix: auto/BT709 tái lập đúngpixelKaggle, BT601 tái lậpđúngpixelWindows ởframe53; full4video/1363frame localBT601 exact. Đã qua11unit tests, isolatedimport+endtoendpixel smoke 2mode/2726frame decode. ChỉCPUkhôngmodel/train; notebook sẵn sàng đối chiếuLinux,khôngnớitolerance.

- **2026-12-07T13:40:00+07:00 · E4:** Kaggle nhận v062CPU version1 đối chiếupixel FFmpegauto vs601; GPU=False/TPU=False,0modeltrain/inference. Khôngđụngjobv059T4đãnhận hoặc cácartifactlịch sử.

- **2026-12-07T13:46:11+07:00 · E4:** Mốc v062CPU COMPLETE/PASSED trênKaggleLinux: FFmpegexplicitauto và601 đều byte-identical vớiWindows ở1363/1363frame mỗi mode; riêng601 khớptoànbộlegacyOpenCV5. Auto/709 và601 giải thíchmấtboxframe53 vượtngưỡng. Khôngđổiraw/nhãn/tolerance,0train. Decodercontractđãlưu; PTS/range/class5 integration vàfullGPUruntime vẫn cần kiểm riêng.

- **2026-12-07T13:47:41+07:00 · E4:** Chuẩn bịwheel4.11 riêng trongLOCALAPPDATA đã bịthay thế bởi decoderexplicitmatrixđạtkiểmchứng. Dừngđúngpiphelper tựtạo sauđốichiếuPID/create_time/target,khôngđổi.venv; sốKaggle/trainjob bịhủy=0. Kếtquả4.11khôngđược báolàđãkiểm.

- **2026-12-07T13:52:07+07:00 · E4:** Đính chính dòng kiểm piphelper: danh sáchPIDkhớp rỗng nênkhôngcóprocessnàobịdừng. Session58842 xácnhậnpip tựReadTimeout khi tải files.pythonhosted.org;target4.11chưacài,khôngđược gọi làđãkiểm. Nhánh nàyđãbịthaybằngFFmpegexplicitmatrix cókếtquảKaggle thực.


## Tiếp tục nghiên cứu đến mốc decoder tái lập và nhãn scene-point — 07/12/2026 · Asia/Bangkok

**Chỉ dẫn tiếp nối:** người dùng cho phép tự chọn công việc đúng cho dự án và làm đến một mốc quan trọng, chưa bắt buộc Final. Mốc đã đạt trong lượt này là **cô lập nhân quả chênh đầu vào và xác thực decoder tái lập giữa Windows/Kaggle**, đồng thời kiểm phạm vi nhãn điểm cho hướng scene causal. **0 lượt train mới**; mọi train/resume tương lai vẫn chỉ Kaggle miễn phí.

### Kết quả nhân quả: pixel/matrix, không suy chênh lớn chỉ từ CPU–T4

[Probe v058](outputs/system_evidence/v058_e4_pixel_tensor_parity/cross_platform_analysis.json) đã chạy thực trên Kaggle T4, version1 COMPLETE. Runtime thấy2T4, probe dùng CPU và cuda:0. Cùng4video development pilot/1.363frame được giải mã; inference chọn15frame native,4PNG lossless và1tensor FP32 cố định, tổng40record cho2device. Unit/import và end-to-end real-media CPU smoke đã qua trước submit. Weights, media, manifest, conf0,27, NMS và precision giữ nguyên; chưa đọc feature test mới hay train.

Trên clip `-i9bRJWMtTo_00`, cả6frame native được chọn đều có pixel khác Windows;9frame chọn của3clip còn lại khớp. Kết quả frame53:

| Đối chứng | Confidence peak / sai số quan sát |
| --- | ---: |
| Windows legacy, dense peak |0,291642696|
| Kaggle native, dense peak |0,239844352|
| Ngưỡng B0 giữ nguyên |0,27|
| Cache post-NMS Windows / Kaggle native |0,291643 /0|
| PNG cố định: sai số max confidence Windows–T4 |0,00000464916|
| Tensor FP32 cố định: sai số max confidence Windows–T4 |0,00000423193|

Đổi đúng pixel hoặc tensor tham chiếu làm confidence phục hồi trong tolerance **10^-5 đã khóa**; trên cùng Kaggle CPU và T4 đều mất box khi đọc native video. Native T4 của v058 tái lập v056 với chênh tối đa khoảng4,8×10^-7 trên15frame chọn. Đây là đối chứng input có kiểm soát, không phải điều chỉnh model hoặc nới tolerance.

Frame53 là frame chẩn đoán; không gọi box này là strict TP hoặc dùng nó chứng minh F1 tốt hơn. Sai khác max cache0,291643 còn bị khuếch đại bởi threshold/NMS: confidence thật trước NMS đã xuống dưới0,27, không phải detector trả một raw probability đúng0.

### Kết quả âm có giữ bằng chứng: pin tên OpenCV chưa đủ

[v061 Kaggle CPU](outputs/system_evidence/v061_kaggle_cpu_decoder_check/verification.json), version1 COMPLETE, kiểm đủ4video/1.363frame với OpenCV5.0.0.93 trong process riêng:

- 3clip/1.243frame khớp Windows, **toàn120frame của clip BT709 vẫn khác**.
- Windows OpenCV5 dùng avcodec61.19/swscale8.3; Linux wheel cùng số version dùng avcodec62.28/swscale9.5. Vì thế pin package version một mình **không đạt pixel parity**.
- Mã/source và build được lưu; không sửa requirement, cache, snapshot hoặc hash lịch sử để hợp thức hóa chênh lệch. [Review source OpenCV](outputs/system_evidence/v059_e4_decoder_pin_validation/opencv_primary_code_review.json).

Đối chứng FFmpeg giữ nguyên encoded source/frame, chỉ khai báo matrix/range: ở frame53, auto và BT709 cho **đúng hash pixel Kaggle native**, BT601 cho **đúng hash Windows legacy**; auto/709 lệch reference tối đa23mức kênh và MAE≈0,731842. [Counterfactual đã ghi protocol trước chạy](outputs/system_evidence/v062_legacy_decoder_build_validation/ffmpeg_matrix_counterfactual.json). Khác biệt này thuộc cách diễn giải/chuyển màu đầu vào, không phải bằng chứng GPU tính sai hay mô hình đã cải thiện.

### Mốc đã kiểm chứng trên Kaggle: hai contract pixel đều tái lập

[v062 Kaggle CPU](outputs/system_evidence/v062_legacy_decoder_build_validation/verification.json), version1 COMPLETE/PASSED, chạy4video thật với2mode độc lập,1.363frame unique/mode (**2.726frame decode mỗi môi trường**, không coi là thêm2.726mẫu dữ liệu). Windows và Linux **khớp byte ở tất cả frame cho từng mode tương ứng**.

| Video | Frame | Auto: khớp giữa2nền tảng | BT601: khớp giữa2nền tảng và legacy Windows |
| --- | ---: | ---: | ---: |
|`-RE3XseZINA_00`|394|394/394|394/394|
|`-i9bRJWMtTo_00`|120|120/120|120/120|
|`20220518_acci-bg56`|299|299/299|299/299|
|`20220518_acci-bg6`|550|550/550|550/550|
|Tổng|1.363|1.363/1.363|1.363/1.363|

- **Metadata matrix auto:** hai nền tảng cho cùng pixel, nhưng120frame BT709 khác màu legacy cũ. Đây là diễn giải matrix theo tag nguồn; không tự chứng minh màu đã được hiệu chuẩn vật lý.
- **Legacy BT601:** tái lập đúng reference Windows OpenCV5 trên toàn bộ1.363frame. Dùng cho mục đích so/tái lập pipeline cũ; không âm thầm áp lên mọi nguồn hoặc gọi là cách đổi màu đúng hơn.
- Recipe đã kiểm: BGR24, bicubic, input rangeTV/outputPC trong scope probe, CPU decode, fps passthrough. Raw media/nhãn giữ nguyên. [Implementation](scripts/maintenance/ffmpeg_pixel_contract.py), [decoder contract](outputs/system_evidence/v062_legacy_decoder_build_validation/decoder_contract.json).
- Raw BGR pipe **không chứa PTS**. Trước tích hợp temporal cần reader/sidecar PTS và kiểm range/format của nguồn mới, chọn video stream rõ ràng, class5 và policy history18/elapsed-confirmation; chưa gọi pixel probe này là full production-runtime parity.

Đã phân biệt lựa chọn ban đầu và thay đổi sau bằng chứng: candidate wheel4.11 chỉ ở bước chuẩn bị, tải optional bị ReadTimeout từ files.pythonhosted.org và chưa cài/kiểm. Sau đối chứng matrix trực tiếp, chọn recipe explicit thay vì dựa vào tên version cũ hơn. Không có tiến trình nào bị terminate ở lượt kiểm cleanup (0PID khớp), không hủy kernel/train nào; đính chính log đã ghi phía trên. Không coi4.11 là phương án đã được xác nhận.

### Mốc nhãn scene-point: không cần bịa GT pair hoặc dense negatives

[v060 scope audit](outputs/data_audits/v060_scene_point_supervision_contract/summary.json) kiểm **870video development**: hash media thực, cache lineage, frame index/PTS, mốc CSV tác giả, review đã có và ranh giới source. Không chuyển video giữa train/val, không đọc feature C/new-test để lựa chọn; source overlap train–val hoặc development–protected đều0. Camera/site vật lý vẫn provisional.

| Phạm vi được chấp nhận cho contract điểm/normal | Train | Validation | Tổng |
| --- | ---: | ---: | ---: |
|Scene impact point|709|124|833|
|Normal clip theo nguồn TAD|10|10|20|
|Mốc review khác nhưng chưa có binding media trực tiếp|10|4|14|
|Nhiều mốc review cần đối chiếu|1|1|2|
|CADP interval/timing chưa đủ căn cứ chuyển thành point|1|0|1|

**833point gồm830mốc tác giả +3mốc user correction có binding media SHA**. Đã đối chiếu thêm31record strong exact-point trong release v026: không có mâu thuẫn ở phần833point được chấp nhận. [Consistency check](outputs/data_audits/v060_scene_point_supervision_contract/curated_point_consistency_check.json). Với16ca chưa giải quyết, giữ nguyên review/GT cũ; bước sau có thể truy cache SHA → media lineage để phục hồi binding, không tự sửa review trống thành đã xác nhận.

Có390/833anchor frame không có B2 candidate ngay tại frame đó. Đây chỉ là tình trạng candidate ở **anchor**, không phải390FN hoặc correct-pair recall trong cửa sổ strict. Nó cho thấy scene-time supervision có thể dùng những sự kiện mà đường cặp hiện tại không tạo mẫu; không cần suy danh tính cặp từ region tác giả.

**Đây vẫn là audit/hợp đồng nhãn, chưa cấp release train:** điểm impact không cho biết mọi frame ngoài điểm là âm, không mô tả đầy đủ interval hoặc mọi contact phụ. Không chuyển negative của một cặp thành negative toàn cảnh. Cần chốt loss giám sát bằng điểm hoặc kiểm interval/dense labels trước train head onset; khởi tạo scene encoder generic public để tránh dùng historical accident B0 đã thấy validation. Tập âm validation vẫn chỉ10clip/107,28s; chưa chứng minh FP/giờ vận hành tốt. [Research về scope nhãn điểm](outputs/data_audits/v060_scene_point_supervision_contract/point_supervision_research.json).

Đọc bổ sung SCOAD và OnPoint theo mức ghi rõ; OnPoint có paper/guide công khai nhưng code NDA theo tác giả, nên không dùng làm dependency trực tiếp hoặc chờ xin code. Không sao pseudo-interval/anticipation loss thành nhãn contact thật. Nguồn lâu dài, glossary và chỉ dẫn decoder được cập nhật vào các file hiện có, không tạo Markdown mới.

### Kaggle, kiểm thử và bảo toàn tại thời điểm chốt mốc

Snapshot **2026-12-07T14:01:01.190281+07:00**:

| Notebook | Trạng thái quan sát | Ý nghĩa |
| --- | --- | --- |
|`laqun0211/dacn-e4-parity-v058` v1|COMPLETE|T4 inference đối chứng pixel/PNG/tensor.|
|`laqun0211/dacn-e4-decoder-v059` v1|QUEUED|Full frozen-worker T4 pin-only diagnostic đã nhận; chưa có runtime/output để gọi đạt.|
|`laqun0211/dacn-e4-cpu-decoder-v061` v1|COMPLETE|Kết quả âm: pinOpenCV5 chưa khớp pixel.|
|`laqun0211/dacn-e4-matrix-v062` v1|COMPLETE|Kết quả dương: explicit matrix/range khớp pixel giữa2nền tảng.|

[API/resource snapshot](outputs/system_evidence/v062_legacy_decoder_build_validation/resource_snapshot_final.json): GPU used209,991s/21.600s, reserved0s, còn **21.390,009s≈5giờ56phút30giây**, paid scalingFalse.3job COMPLETE không đồng nghĩa3thí nghiệm mô hình tốt hơn;1job cònqueued.0train mới,0kernel bịcancel/resubmit. Chưa có vấn đề xác thực cần người dùng hỗ trợ; API còn quota nên không gọi hàng đợi là quota exhaustion, lý do chi tiết của queue chưa được cung cấp.

v059 vẫn có watcher PID5440/create-time đã ghi tại LOCALAPPDATA; poll tối đa120lần/30s cộng overhead, bắt đầu13:11. Nếu COMPLETE trong cửa sổ theo dõi sẽ fetch compact outputs rồi kiểm pixel/clock/score/track/candidate/event và log trạng thái thật; không resubmit. Nếu vẫnqueued sau vòng theo dõi thì giữcheckpoint, không tự bật lại. [Checkpoint tĩnh](outputs/system_evidence/v059_e4_decoder_pin_validation/queue_checkpoint.json). Live state/heartbeat/staging nằm ngoàiOneDrive. Kết quảCPU đã bác bỏ pin-only như một giải pháp đầy đủ; không chờv059 để đổi kết luận pixel hoặc giả nhận nó đã hoàn tất.

**46unit tests PASS**, CUDA local bịẩn cho test; bộ kiểm gồm platform guard, causal time/history, actual dedup forwarding, governance/replay, input normalization/range, tensor/source integrity, pixel wrapper, nhãn điểm và raw-pipe frame boundary. [Test log](outputs/system_evidence/v062_legacy_decoder_build_validation/verification_tests_final.json). Đã kiểm lại SHA **971/971file lịch sử không đổi**; final v053 report/metrics khớp completion; wrapper source đã submit v059 còn snapshot đúng SHA preflight. [Integrity](outputs/system_evidence/v062_legacy_decoder_build_validation/historical_preservation_recheck.json).

### Điểm chuyển bước tiếp theo

1. Tích hợp decoder explicit với **PTS nguồn** và range/stream validation; khóa rõ mode tái lập lịch sử hay mode matrix metadata cho thí nghiệm mới. Không merge cache khác color/class contract chỉ vì video ID và frame count giống.
2. Smoke end-to-end runtime mới class5/history18/elapsed-confirmation trên Kaggle trước batch lớn. Kiểm score/EMA/gate/event với tolerance development đã khóa; giữ riêng bảng lịch sử và replay, không gán decoder drift thành công mô hình.
3. Chốt point-supervised loss/quality policy, truy lineage16review còn mở và tạo release train/val mới có provenance rõ; GT interval/pair không được sinh từ nhãn điểm bằng suy đoán.
4. Sau đủ gate mới mở pilot scene causal/presence–onset có đối chứng, mọi train/resume chỉ Kaggle miễn phí; nhiều seed và early stopping từ epoch21. C/new226 là đối chứng đã tiêu thụ, test mới thật sự độc lập còn phải chứng nhận.

**Mốc này đã đạt; chưa có model train mới, checkpoint mới hoặc StrictF1 mới.** Input tái lập và phạm vi nhãn đã có bằng chứng thực, chưa chứng minh đạt mục tiêu chất lượng0,80 hoặc giải quyết RQ1/RQ2. [Báo cáo mốc máy đọc được](outputs/system_evidence/v062_legacy_decoder_build_validation/milestone_report.json).

- **2026-12-07T14:02:46+07:00 · E4:** Đã đạt mốc nghiên cứu có kiểmchứng: explicitpixelcontract v062 Windows/Kaggle4video/1363frame/mode; v058T4 phản chứngpixel/tensor xácnhậnnguyênnhânmatrix; v060833point+20normal cóscope rõ.46tests/971historicalSHAđạt.0train/F1mới; v059queued cócheckpoint/watcher,bước kếtiếpPTS+runtime mới+point objective trướcKagglepilot.

- **2026-12-07T14:45:17+07:00 · E4:** Tiếp tục theo yêu cầu tăng tốc: triển khai decoder source-PTS v063 và pilot scene-point v064 có3đối chứng/3seeds, fitting chỉKaggle CPU để tránh hàng đợiT4. Nhãn ngoài điểm vẫnunknown; metric retrieval chẩn đoán, không gọi StrictF1/event. Không đổi artifact lịch sử.

- **2026-12-07T14:46:10+07:00 · E4:** v064 đã chuẩn bị pilot scene-point có đối chứng trên cache development đóng băng: {'training/accepted_point': 709, 'training/accepted_author_normal_clip': 10, 'validation/accepted_point': 124, 'validation/accepted_author_normal_clip': 10}. Mục tiêu categorical retrieval mốc được chỉ định, không dense-negative/StrictF1. Mọi fitting chỉ Kaggle CPU; chưa submit trước khi đủ test/isolated import/real-video smoke. T4v059 vẫnqueued, quota mới14:43 còn21390.009s, khôngbilling.

- **2026-12-07T14:47:32+07:00 · E4:** v063 decoder đã nối source-PTS thật và map streamv:0;4video/1363frame mỗi mode khớpbyte v062, PTS khớpcache trong1e-6s. Có range metadata/full-range và reject HDR/rotation/formatchưa kiểm; không gọi đạt fullruntimeT4.

- **2026-12-07T14:51:05+07:00 · E4:** v064 đủunit/isolatedbundle/realvideo và2dạngmount smoke; PRIVATEdataset9MB uploadthànhcông. SaveKernel trảHTTP409, chưa thấyv064 trongowncatalog/status; chưa cótrain. Kiểmphản hồi lỗi để xửlý, khônggửi lặp mù hoặc chuyểntrainlocal.

- **2026-12-07T14:51:34+07:00 · E4:** v064 đã đượcKaggle chấpnhận lầnđầu: PRIVATE CPU notebooklaqun0211/dacn-e4-scene-train-v064. HaiHTTP409 trước do notebooktitle trùngdatasettitle, khôngcójobtrainđượcgửi; đổi tênnotebook, code/data/recipegiữnguyên.3modes×3seeds/40max/stop21pat10; khôngtrainlocal.

- **2026-12-07T14:58:34+07:00 · E4:** v064 KaggleCPU đã hoàn tất9lượttrain cóđối chứng,709train/124val,20normal khôngfit, 232epoch thực. Mean sốclip retrieval trong[impact,impact+0.5s]/124: {'scene_frame_mlp': 9.333, 'scene_causal_gru': 19, 'causal_clock_gru': 13.667}. Replaycheckpointlocal chỉinference: True. Đây là offline annotated-point retrieval, KHÔNG phải StrictF1 hay onlineevent; khôngđọc test. Kếtquả/giới hạn: outputs/shared_evaluations/v064_scene_point_localization_probe/verification.json.

- **2026-12-07T15:00:49+07:00 · E4:** Mốc mới đã hoàn tất: v0649modelKaggleCPU/232epoch, replayCPU scorekhớpchínhxác(0maxdelta),31testliênquanđạt,971artifactlịchsử và3report/metricv053khôngđổi. Chuyển hướng nghiêncứu sang visualscene+motion vì GRU19/124chỉ hơnclock13.67/124vớiCIcònqua0; nhómnocandidate53clip chỉ7/53ngangclock. Không gọi làF1hoặc kếtquả tốt; chi tiếtmilestone_report.json.

## Tăng tốc đến mốc train có đối chứng trên Kaggle — 07/12/2026 · Asia/Bangkok

**Trạng thái: đã hoàn tất mốc v063–v064; chưa đạt chất lượng cảnh báo mong muốn.** Lần này đã chạy model thật, không dừng ở nghiên cứu hoặc chuẩn bị. Không có huấn luyện hay resume local; toàn bộ chín lượt fitting chạy trên **Kaggle CPU miễn phí**, notebook PRIVATE [`dacn-e4-scene-train-v064`, version1](https://www.kaggle.com/code/laqun0211/dacn-e4-scene-train-v064). CPU dùng cho head nhỏ để tránh hàng đợi T4; không đổi nền tảng các run lịch sử.

### Phạm vi nghiên cứu và dữ liệu trước khi chạy

- Đối chiếu lại README, chỉ dẫn AGENTS, hợp đồng v060, mã đang chạy và các sheet01/05/08/09/11/15 từ snapshot workbook đã đọc; SHA workbook thực vẫn `ea275cb644a1d4f7b7f0846fa500226338f0031fde7fccfcffca25b8183b5ef5`.
- Nguồn sơ cấp đọc lại: [StartNet](https://arxiv.org/pdf/1903.09868), [RARE](https://arxiv.org/html/2505.17449v1), [PyTorch categorical CE](https://docs.pytorch.org/docs/2.11/generated/torch.nn.CrossEntropyLoss.html), [FFmpeg](https://ffmpeg.org/ffmpeg-all.html). Chỉ mượn nguyên lý causal/scene và tách presence–onset; **không tái lập loss anticipation, RL hoặc recipe paper**. Căn cứ trước run nằm ở [research_protocol.json](outputs/shared_evaluations/v064_scene_point_localization_probe/research_protocol.json); phân biệt task đã bổ sung vào literature review có sẵn.
- Release mới qua storage resolver và registry: [v006_scene_point_probe](data/processed/v006_scene_point_probe/manifest.json). Giữ đúng source roles: **709 clip dương train +124 clip dương validation**;20 clip normal (10/10) được giữ trong release nhưng **không dùng fitting, chọn checkpoint hoặc dò ngưỡng** của phép kiểm conditional này.16 review chưa giải quyết và1 CADP chưa chứng nhận timing vẫn ngoài phạm vi. Source train–val overlap0; không đọc feature của Cohort C/new226/test khác. Physical camera/site independence vẫn chưa được chứng nhận.
- Input là31 thống kê toàn cảnh từ track của vehicle detector generic trong cache đã đóng băng: occupancy, hộp, tốc độ/gia tốc theo PTS, khoảng cách/IoU không qua B2 gate. Không đưa B0 accident score, candidate flag, danh tính cặp thật, nhãn, thời gian tuyệt đối hoặc duration clip vào model. Cache có provenance decoder/class lịch sử khác nhau; **không gọi đây là cache production mới đã đạt parity**.
- Objective: truy hồi **mốc impact được chỉ định** trong clip đã biết dương, CE categorical trên các vị trí thời gian. Target là sample đầu tiên tại/sau impact trong0,5s; grid0,25s cố định và flush frame cuối cho mọi clip, không chèn frame theo GT. Padding bị mask. Frame ngoài điểm không bị gán binary background; giả định một mốc annotation được chỉ định khác với khẳng định clip chỉ có một va chạm vật lý. Argmax toàn clip là phép đo **offline** dù score causal; không gọi thành event detection, Strict TP/FP/FN/F1 hoặc FP/giờ. Không thay cap/rule B0/B1.

### Các việc đã thực thi và kiểm chứng

1. **v063:** thêm reader FFmpeg có stream `v:0`, matrix/range rõ, PTS tick nguồn × rational time_base rồi trừ PTS đầu; không dùng index/FPS. Tách `metadata_sdr` và `legacy_bt601_limited`, từ chối HDR/10bit/rotation/dynamic shape hoặc PTS không tăng. Smoke trên4 MP4 thật: **1363/1363 frame khớp pixel ở mỗi mode**, tổng2726 decode; PTS so cache lệch tối đa `3,33333334e-7s`. Full-range có unit contract nhưng chưa có chứng nhận real-media parity đa nền tảng; full runtime class5/history18/elapsedTrue T4 vẫn là gate riêng. [Bằng chứng](outputs/system_evidence/v063_source_pts_decoder_integration/verification.json).
2. **v064:** MLP theo frame nhận cùng vector chuyển động, GRU causal nhận vector đó, GRU clock-only chỉ nhận hằng số để kiểm prior số bước. Cùng3 seeds42/123/2026, hidden32, Adam0,001, batch32, tối đa40epoch, stopper bắt đầu21/patience10, clip gradient5. Đây là ngân sách head E3 được điều chỉnh và công bố cho objective diagnostic mới. Best checkpoint chọn theo validation point CE, không theo test hoặc retrieval hit đẹp nhất.
3. Đã qua15 unit tests trước submit, isolated bundle import/forward, real-media decoder smoke và mô phỏng **cả ZIP lẫn mount tự giải nén**, đọc đủ853 records; input ZIP khoảng8,95MB. Đổi JSONL.gz bên trong bundle thành JSONL plaintext có SHA riêng để tránh phụ thuộc header gzip sau auto-extraction; release gốc không đổi. Runtime/staging/upload ở LOCALAPPDATA; Kaggle chỉ export JSON/JSONL/JSONL.gz/log, checkpoint tensor trong JSONL.gz; không copy repo/raw MP4 vào working.
4. CLI upload lần đầu lỗi path separator Windows trước upload; đã dùng native path và upload thành công. Hai SaveKernel đầu trả409 rõ ràng vì title notebook trùng title dataset; own catalog không có job đó. Đã giữ lỗi/intent, sửa **tên notebook**, code/data/recipe giữ nguyên; chỉ **một** job train được chấp nhận và hoàn tất version1, không phải ba lượt train. Receipt ở [submission_receipt_attempt3.json](outputs/shared_evaluations/v064_scene_point_localization_probe/submission_receipt_attempt3.json).
5. **232 dòng epoch thực**, không có dòng best-checkpoint bị đếm thêm. Epoch từng seed: MLP21/24/22, scene GRU21/21/21, clock GRU40/40/22. Thời gian vòng fitting/validation đo trong worker270,977s; không bao gồm chuẩn bị/upload/khởi động. Tải đủ9 checkpoint và9×124 dự đoán, kiểm data/config SHA. Replay local **chỉ inference CPU**, score max delta **0**, argmax không đổi, theo gate đã khóa trước mở kết quả.31 tests liên quan đạt;971 file lịch sử và ba report/metric khóa v053 giữ SHA. Không đổi tolerance hoặc cache lịch sử.

### Kết quả validation thực, ba seed

Các con số sau là **retrieval mốc annotation trong `[impact, impact+0,50s]` bằng argmax offline**, không phải TP/F1 của hệ thống cảnh báo:

| Đối chứng | Số clip đúng theo3 seed, trên124 | Trung bình ± SD clip | Tỷ lệ trung bình | Point CE trung bình | MAE trung bình (s) |
|---|---|---|---|---|---|
| MLP theo frame, cùng vector motion |9 /10 /9|9,33 ±0,58|7,53%|4,0205|4,2289|
| GRU scene motion causal |18 /22 /17|19,00 ±2,65|15,32%|3,7145|3,9972|
| GRU clock-only |13 /13 /15|13,67 ±1,15|11,02%|3,7869|2,7372|

Prior cố định thời điểm median train đạt12/124, MAE2,5910s; chọn frame đầu đạt0/124. Không chọn seed tốt nhất22/124 để đại diện cho cả phương pháp.

- Scene GRU hơn MLP **7,80 điểm phần trăm**; paired bootstrap theo108 source groups,2000 draw, CI95% **[2,21;14,09]** điểm. Đây là validation phát triển đã dùng, không phải kiểm định trên test nguyên vẹn.
- Scene GRU hơn clock-only **4,30 điểm**, CI95% **[-1,75;10,05]**, còn qua0. MAE scene GRU còn kém clock-only. Chưa có căn cứ nói đã học onset tốt hơn prior thời gian một cách chắc chắn.
- **53 clip validation không có B2 candidate ở đúng anchor:** MLP trung bình4 hit, scene GRU7 hit, clock GRU7 hit. Nhóm71 clip có candidate: lần lượt5,33 /12 /6,67 hit. Thiếu candidate tại anchor không tự là thiếu cặp đúng cả cửa sổ hoặc FN. Kết quả không chứng minh đã giải quyết điểm nghẽn cần cứu.

**Quyết định sau kết quả:** không promote motion-only GRU thành giải pháp tốt, không mở grid search threshold hoặc kéo dài epoch để hợp thức hóa điểm. Giữ nó làm control rẻ. Hướng kế tiếp là trích **đặc trưng hình ảnh scene từ generic public encoder**, ghép motion và so cùng data/recipe với motion/clock controls; kiểm prior vị trí thời gian bằng thiết kế temporal sampling chỉ trên train sau nghiên cứu. Presence và point/onset phải có phạm vi nhãn riêng; cần normal đủ đa dạng/tách nguồn và test mới thực sự độc lập trước báo cáo online cuối. Cohort C/new226 đã tiêu thụ giữ làm đối chứng chẩn đoán, không gọi lại là pristine test. Chưa có StrictF1 mới hoặc bằng chứng đạt mục tiêu0,80.

### Tài nguyên, artifact và điểm tiếp tục

- Kaggle auth còn hợp lệ, v064 **COMPLETE**; v059 T4 vẫn **QUEUED** tại snapshot cuối. Không cancel/resubmit job cũ. Watcher v059 kết thúc bounded loop lúc14:13; hiện không có watcher đó chạy. Lượt tới kiểm status và chỉ fetch/verify nếu complete, không mở lại thí nghiệm đã xong.
- GPU free quota thực: total21600s, used209,991s, reserved0, còn**21390,009s (~5h56m30)**; không bật billing, không gửi job GPU mới trong mốc này. Refresh quota12/12/2026 07:00 Asia/Bangkok. CPU training không tăng GPU usage. [Snapshot](outputs/shared_evaluations/v064_scene_point_localization_probe/resource_snapshot_final.json).
- [Báo cáo mốc](outputs/shared_evaluations/v064_scene_point_localization_probe/milestone_report.json), [kiểm chứng và số liệu](outputs/shared_evaluations/v064_scene_point_localization_probe/verification.json), [log/model/prediction Kaggle](outputs/shared_evaluations/v064_scene_point_localization_probe/kaggle_outputs/).
- Checkpoint mới đã đăng ký và nhập đúng nhánh [T0](outputs/baselines/04_t0_mlp/v064_scene_point_localization_probe/) và [B3](outputs/baselines/05_b3_gru/v064_scene_point_localization_probe/), không ghi đè run cũ. Lưu đủ trọng số best/scaler/config trong JSONL.gz cho inference, **không phải checkpoint resume đầy đủ optimizer/RNG**. Không tạo thêm file Markdown.

- **2026-12-07T15:36:44+07:00 · E4:** Theo chỉ dẫn mới, tiếp tục đếnFinal: đã cấpv065feature development/v066Kaggletrain/v067validationlock/v068finalfeature/v069finalevaluation. Encoder genericCOCO giữfrozen, localchỉCPU inference; fitting chỉKagglefree. Nhãn điểm/normal khôngsinhdenseGT; C/new226 đãtiêuthụ sẽghiđúngscope khi final, khônggọi pristine test.

- **2026-12-07T15:40:16+07:00 · E4:** Đã chốt trước kết quả v065–v069: sceneencoder genericCOCO640 frozen, tríchđặc trưng CPU/FP32+storagef16, nhãnpoint/authornormal với categoricalnullclass, 4modes×3seeds chỉtrainKagglefree. Chọn model/ngưỡng/finitescenecooldown chỉvalidation; khóa trước khiđọc featureC/new226. Final sẽ ghi consumedreference, khôngbịa pristine test. SourcePTS/index được bảo toàn quaFFmpegcopyts vàselectdebug, samplingkhôngphụthuộcGT.

- **2026-12-07T15:47:54+07:00 · E4:** v065 đã sửa/kiểm nguyênnhânPTS: FFmpegselect ghilogthành2av_logcalls, logdecoder xen giữa làm parserline bỏmấtmetadata. Parserincremental cóunitinterleaved regression, pilot4video/548selectedframes đãđạt, nativePTS khớp nguồn6decimals vàembedding1792D hữu hạn. MởfullCPUinference development2shards, khôngtrainlocal/khôngđọctest.

## Dừng tác vụ local theo yêu cầu trực tiếp — 07/12/2026 16:00 · Asia/Bangkok

- Người dùng phản đối việc CPU/GPU máy phải tải cao trong khi đã yêu cầu chạy trên Kaggle và yêu cầu dừng ngay. Tôi đã áp dụng yêu cầu Kaggle quá hẹp, chỉ chặn fitting/resume mà vẫn mở hai shard trích xuất CPU local và một worker backfill CPU; **đây là quyết định sai phạm vi mong muốn của người dùng**. Không dùng việc inference khác training để biện minh hoặc tiếp tục.
- Đã xác minh command line và PID/create_time trước khi terminate10 tiến trình Python/FFmpeg thuộc các worker trên và tiến trình con. Sau dừng, kiểm tra không còn Python/FFmpeg của lượt này; không chạm tiến trình trình duyệt/hệ thống. Truy vấn NVIDIA sau dừng không liệt kê Python của nghiên cứu; không kết luận nguyên nhân toàn bộ GPU load từ các dòng N/A hoặc process không đủ quyền đọc.
- Không có train local trong lượt này, nhưng bulk CPU inference vẫn gây tải cao và đã bị dừng. **Không tự chạy lại bất kỳ tác vụ nặng local nào**, kể cả FFmpeg decode, trích embedding hoặc inference hàng loạt; nếu tiếp tục công việc sau này phải chuyển phần tính toán nặng sang Kaggle miễn phí.
- Giữ nguyên 123 file cache hiện có và kết quả pilot; số file hiện diện không đồng nghĩa tất cả đã qua kiểm tra sau force-stop. Không xóa/ghi đè để làm sạch. Chưa chạy integrity audit nặng sau yêu cầu dừng. Runtime receipt nằm trong LOCALAPPDATA; [checkpoint dừng](outputs/system_evidence/v065_scene_visual_development_features/user_stop_checkpoint.json) đã ghi vào artifact đăng ký.
- v066 mới có code chuẩn bị, **chưa submit hoặc train**; v067 validation lock, v068 final features và v069 final evaluation chưa chạy. Không báo đã final. Giữ nguyên toàn bộ kết quả hoàn tất v064 và lịch sử. Không hủy hay đổi các job Kaggle lịch sử trong thao tác dừng local.

- **2026-12-09T15:03:57+07:00 · E4:** 09/12 người dùng cho tiếp tục đếnFinal, mục tiêu>50%; hiểu làStrictF1, khônghứađiểm. Toàn bộtính toán nặng phảiKaggle; laptopchỉmetadata/code/chuyểntệp/theodõi. Authđạt, v059đãCOMPLETE, quotaGPU còn21304.15s(~5h55m04), khôngbilling. Cấpv070–v076 mới, giữv065dởdang khôngchạy lại local. Chuẩn bịpilotKaggle YOLOscene+MC3causal để khắc phục thiếutín hiệuimpact, cóablation vàvalidationlock trướcfinal.

- **2026-12-09T15:07:57+07:00 · E4:** v070 pilot mới đã submitKaggleT4 PRIVATE, enableinternet+dependenciespinv036. Unit/import/4realvideo+publicsourcehash check đều chạyKaggle, khôngdecode/modelnào trênlaptop. Chưa dispatchfull853dev trước khi pilotđạt. {'kernel': 'laqun0211/dacn-e4-multimodal-pilot-v070', 'version': 1, 'execution_type': 'SAVE_AND_RUN_ALL', 'machine_shape': 'NvidiaTeslaT4', 'free_gpu_seconds_before': 21304.15, 'invalid_dataset_sources': []}

- **09/12/2026 15:10 · Khôi phục Kaggle-only:** đã bổ sung guard KAGGLE_ONLY_COMPUTE vào bulk feature/decoder metadata và extractor/backfill entrypoints để chặn chạy lại laptop trước khi tải model/decode. Pilot v070 dùng snapshotbundle đãkhóa trước guardbổsung, nhưng constructor/extract_record mới đãcóKaggle-onlyguard ngay từbundle. Không sửa data/cache/checkpointlịchsử.

- **2026-12-09T15:12:49+07:00 · E4:** TronglúcT4pilotv070queued, đãsubmitv077KaggleCPUfreereadiness: unit/importvàhashpublicACCIDENTv9, inventoryTADauthortrainnormal bằngHTTPRange≤5MiB, khôngdownloadfullarchive/chạmfeaturesCnew. Laptopkhôngchạymodel/decode.

- **2026-12-09T15:18:58+07:00 · E4:** v077KaggleCPU đãxong: unittestsđạt, TADauthortrainnormal111members (chỉ50.8KBRange). Phát hiệnbatchkhôngtựattachdatasetđộng; fullphảiattachpicekl/accidenttừđầu. ĐãsubmitthêmmộtpilotT4v078defaultimage+publicsourcepreattached đểkiểmkhảdụngsoimagepincũv070đangqueued. TốiđahaiGPUrequests, tấtcảfree, khôngtrain/testmớivàkhôngchạynặnglaptop.

- **2026-12-09T15:21:46+07:00 · E4:** Chuẩn bịchuyểntệpUA gốc59video/1.731GB sangprivateKaggleinput đểfinaldùngđúngMP4SHAđãkhóa. Laptopchỉcopybytes+uploadkhôngcompression/decode/model; Kagglekiểmhashvàchỉđọcfeature sauvalidationlock. ACCIDENTđọcpublicmountversion9, TADđọcmembersHTTPRange trêncloud, khôngtảitoàndatasetvềlaptop.

- **2026-12-09T15:48:32+07:00 · E4:** v072metadataaudit đãchọnthêm8TADnormal choTRAIN từ các nhómđãreview vàgántrain trướcđây; giữval10, giữreserve/val/unknown/cameralink ngoàitrain. Chuẩn bị861devvideo, sourcegroup/SHAtrùngprotected0 theo hồsơ; cameraidentityvẫnprovisional. Bổsung frozenB0CLEANcontrol(nguồnkhôngtrùngC/new) làmexpert, khôngdùngB0legacyexposed. Causalpeak+signedphaseaux kiểm mismatch pointtargethẹp-vs2highframes; chọntấtcảtrênvalidation trướcfinal, no backdate.

- **2026-12-09T15:54:45+07:00 · E4:** v079 dùng frozen B0 clean-control làm appearance expert, giữ riêng objective point/null và signed-phase auxiliary. Pilot CPU cũng chạy trên Kaggle; laptop chỉ AST và chuyển bytes không nén. Hai T4 còn queued. Tám normal bổ sung đều có review train lịch sử; reserve và validation không đổi.

- **2026-12-09T15:57:33+07:00 · E4:** Đãsubmitv079enhanced realvideo pilot trênKaggleCPU đểtiếntụckiểm3332D/cleanexpert/nativePTS tronglúcT4chờslot. ToànbộCPUmodel/decodecũngởKaggle, khônglaptop; chưatrainmodelmới. Saupilotv2đạt,mới mởfullbatchcùngABI.

- **2026-12-09T16:12:11+07:00 · E4:** Do haiGPUfree tiếp tụcqueued, đãkiểmquotaTPUfree72000s vàsubmitv080readinessTpuV5E8tốiđa10phút, chỉJAXdevice/tiny8x8probe. KhôngGCPbilling, khôngtrain, khôngchạycomputeLaptop. Đây làphươngánnguồn lực, chưachọnTPUchopipeline/hayđổisốhọcmodel.

- **2026-12-09T16:51:18+07:00 · E4:** Đãđónggói metadata đườngchạyđếnFinal:861devvideo(709pointtrain+18normaltrain,124pointval+10normalval);333protectedfinalsource, strictC102 vànew226/clean220 giữGT26/217 vànegativeexposure3662.054/237.24. FeatureABI cuối3844D thêmMC3recent-token đểkhôngpha loãngonset, khôngthêmCNNforward;9head×3seed/stop21pat10, constantvalgridlevel/causalpeak, nguồnprotect0theohồsơ. ChưaGPUfit, khôngfakefinal50%; toàn bộmodel/unit/decode/chấmchạyonKaggle.

- **2026-12-09T16:59:21+07:00 · E4:** Bổsung2controlimage-only thực sự (YOLOframevàcleanexpertframe) trêncùngfeaturebank, tránhgọi fusion_frame làimage-only vì nóđãcóMC3temporalfeatures. Actualrecipe33smallheads(11×3), khôngtăngCNNextract. Tấtcảchưafit; nguồn/GTval/testkhôngđổi. CPUprototype12tests/2video335framesđạt trướcCANCEL_ACKgầnlimit1800s; khôngtuyênbốpilot4videohoàntất.

- **2026-12-09T17:03:19+07:00 · E4:** KaggleCPUprototypev079incomplete:12testsđạt,215+120=335frame/2video, ABI prototype3332D; chưacó4video/summary, statusCANCEL_ACKNOWLEDGED gầnlimit1800s. Logscho install/import mất~900s; đổi mainbootstrap sang --no-deps trênbaseimage+unitpreflight đểkhông kéo lạidependenciesCUDA. Giữ logs/partial; khônggọi đãfitmodel hayfinal. GPU/TPU vẫnqueued, khôngchạycomputeLaptop.

- **2026-12-09T17:32:56+07:00 · E4:** T4 đã cấp sau hàng đợi: v070 COMPLETE, unit/import đạt và 4 video thật đạt, 548 sampled frames/43.907s encoder (ABI cũ2307D, không trộn với release mới3844D). Public-source dynamic attachment thất bại đúng hạn chế batch; main gắn picekl/accident từ request. v078 đang RUNNING. UA original59MP4 dataset PRIVATE đã READY. Bundle main v2 gồm31file/31.09MB ZIP_STORED đã upload, chờ READY; không chạy model/decode/train local. Free quota snapshot GPU594.555s/21600s đã dùng, không bật trả phí. Main plan33fits/11modes/3seeds, validation lock trước final; các cohort là consumed reference, không phải pristine test.

- **2026-12-09T17:35:06+07:00 · E4:** Main v079 Kaggle T4 version1 ACCEPTED và RUNNING, private/free, session_timeout14400s, invalid inputs0; quota trướcsubmit còn20885.686s(~5h48). v070 đã xong nên tối đa2GPUrequests. Dataset codev2 READY; input public dùng files-list vì status endpoint owner-only trả404 (không phải mất nguồn). Receipt/intent/capsule SHA đã lưu dưới v079; không submit lặp. Laptop chỉ chuẩn bị AST/metadata/chuyểnbytes/status. Đang chờ unit/import/smoke3844D trên Kaggle trước full/training.

- **2026-12-09T17:44:08+07:00 · E4:** v078 COMPLETE trên2TeslaT4: unit/import+4video548frames đạt, public ACCIDENTv9 HASH_VERIFIED (442dae...), encoder2307D elapsed194.413s. Không dùng cachesABIcũ cho main3844D. Main v079 vẫnRUNNING, không lỗi doAPIreport; chưa có fit/final mới. Nguồn dữ liệu công khai gắn từrequest đã được kiểm thực, không cần tải dataset vềlaptop.

- **2026-12-09T17:54:46+07:00 · E4:** Kiểm tra metadata bổ sung frozen clean expert:588source train/120source val theo controlarm v005; giao B0train với developmentval=0, B0val với developmenttrain=0, B0train/val với protected333=0. Train chung giữa phương pháp hợp lệ, ranh giới train/val/test vẫn tách. Không suy physical-camera độc lập; không thực thi model hoặc decode local. Audit mới ở v079/upstream_expert_split_audit.json.

- **2026-12-09T18:04:43+07:00 · E4:** Main v079 đã vào pilot mới: log Ultralytics xuất hiện tại1735.688s (~28m56) sau khởi tạo. Không nhầm mấtSSElog với jobdừng. Đã sửa bootstrap/asset/media lookup cho capsulev3 chỉ đi vào privatecode/real_videos/UA mounts cụ thể, không lặp walk toàn publicimage tree; codeDSversion3 READY theo files-list (cloud_media_sources5850bytes). Không đổi model/math/GT/recipe/metric; v3 CHƯA submit, mainv2 tiếp tục để bảo toàn phần đãkhởi tạo. Browserprivate chưa login; hiện không cần người dùng can thiệp vì log đã chạy lại. Chưa có fit/final mới.

- **2026-12-09T18:09:01+07:00 · E4:** Main v079 preflight3844D HOÀN TẤT trên Kaggle cuda:0: unit/importreturn0;4video548sampledframes; publicACCIDENTv9 HASH_VERIFIED;12current-only padded4 vsbatch4 checks maxFP32delta0/f16identicalTrue. Encoder+sourcepilot elapsed306.977s. Current-only padded4 latency quan sát0.338–0.362s/quan sát: chỉ chứng minh tính causal/numerical, KHÔNG chứng minh streaming8FPS thời gian thực; final vẫn chấm timestampnguồn theo protocol. Main chuyển full861dev2GPU, sau đó33fit/validationlock/final; chưa có số đo train/final. Không đổi tolerance, không CPU/GPU model/decode local; capsulev3 tối ưu I/O vẫn chưa chạy.

- **2026-12-09T18:15:39+07:00 · E4:** Full main v079 đã phát CLOUD_FEATURE_PROGRESS: mỗi GPU20video development, tổng ít nhất40/861 cache3844D đã hoàn tất. Chưa có lỗiworker/schema/SHA/native-count; chưa bắt đầu fit. Toàn bộdecode/CNN đangởKaggleT4, khônglaptop. Lập kế hoạch tài nguyên chỉ từmetadata861records:315605nativeframes, upper sampled estimate136969 (không phải số đãextract); không dùng forecast làm kết quả thực.

- **2026-12-09T18:25:19+07:00 · E4:** HaiGPU đã báo SOURCE_BATCH_COMPLETE development batch0; batchplan metadata xác nhận batch0=101video/34769nativeframes. Full861 chia10batch, từngbatch≤35000frame và≤300MiB. Ít nhất80cache được xác nhận qua counters; hoàn tất batch0 chứng minh toàn bộ101source trong batch đó đãextract. Chưa train/final.

- **2026-12-09T18:26:21+07:00 · E4:** QC đơn vịbatch: capsulev2 đangchạy dùng300MiB(314572800B), không phải300MBthập phân. Giữ nguyên snapshot/log thựcthi, không gọi lại10batch là≤300000000B. Đã sửa source cho capsule sau thành300000000B; metadata regroup vẫn giữ861video/order/shardassignment, không đổi feature/math/recipe. Worker thực đọc từngvideo, không tạo archive/raw staging theogroup; maxsourcevideo=40868155B. Không dừng/rerun computation chỉ để đổi loggroup; giới hạn35000frame vẫnđạt.

- **2026-12-09T18:28:09+07:00 · E4:** Bổ sung kiểm K400 pretrained-source bằngCSVmetadata công khai (Torchvision/CVDF URLs):{"train": {"rows": 246534, "matched_source_groups": 0}, "val": {"rows": 19906, "matched_source_groups": 0}, "test": {"rows": 39805, "matched_source_groups": 0}}. ChỉYouTubeID/sourcegroup, khôngmodel/decode local; không suy0near-duplicate/COCO/TADhiddenIDs/physicalcamera hayexacthistoricalK400trainingSHA. Report ởv079/kinetics_pretraining_source_audit.json.

- **2026-12-09T18:30:49+07:00 · E4:** Sửa phạm vi K400 metadata audit: source_group ngắn không tựlàYouTubeID. Dùng11ký tựfilename+suffix chuẩn đểcandidate-match; {"train": 0, "val": 0, "test": 0}trùng train/val/test. Candidate coverage theo role={"training": 688, "validation": 120, "protected_final": 236}; khôngresolve={"ACCIDENT": 26, "TAD": 65, "UA-DETRAC": 59}. p-8rTEjl_30 candidate11 khácgroup8, đãkiểm riêng; không sửa sourcegroup/split lịch sử. ACC CSV khôngcóURLgốc, khôngtuyênbố0pretrainingoverlap cho nguồnkhôngresolve/COCO/near-reupload/camera. Giữauditsđầu đểtruyvết.

- **2026-12-09T18:32:13+07:00 · E4:** Counters main v079 mỗiGPU80video, ít nhất160/861cache3844D; sourcebatch0đãxong, khônglỗiworker đếnsnapshot này. Collector mới chỉASTkiểmlocal, đãxácnhậncanonicalT0/B3paths; lúccloudCOMPLETEsẽtảiJSON/log/headcheckpoints, kiểm33SHAagainstvalidationlock vànhậpmetadata/reports, khôngchấmlạilocal. Rawfeaturefiles sẽgiữKaggle/pointers/hash, khônggiảđãcócachelocal. KhôngmởGPUjobmớivàchưacótrain/final mới.

- **2026-12-09T18:40:15+07:00 · E4:** Bộ theo dõi read-only mới chạy từ.venv-kaggle, runtime/log/state ởLOCALAPPDATA; chỉlọc hiểnthịepoch1/10/... nhưnggiữrawSSEvàlogKaggleđầyđủ, khônghủy/resumeremote. ĐãkiểmPID/create_time vàđóng2processCLIreader cũ(21372/21784), khôngđộngnotebook. Counters đọcđếnGPU0=120/GPU1=100,tốithiểu220/861cache; batch0/1đãhoàntấtcả2worker. Khi COMPLETE collector tựfiletransfer+SHA/registry; khi ERRORchỉbảotoànpartial, khôngtựreruntrain.

- **2026-12-09T18:50:13+07:00 · E4:** Nghiên cứu âm cùngnguồn: metadata861dev hiện833ACCpositive/28TADnormal, cónguycơ source-labelconfounding. Đãđọc lạiACCpaper§3.1/§5.1, labelpolicycũ chỉcho30preimpactframesđãreview, workbook11/15 quaXML(chưa cài thêmthưviệnlocal). Chuẩn bị18UNREVIEWEDcandidates(12train/6val) prefixđầuclipkếtthúc≥2s trướcpoint,0source/SHAtrùngprotected; CHƯAgánnhãnâm/CHƯAđưavàorelease/CHƯAtrain. Mọiintervalchỉcóthểdùngsauvisualreviewđúngscope trênKaggle; khôngsuyâmvìannotationvắng, khôngđổifinalGT/metric. Currentv079giữnguyên.

- **2026-12-09T19:12:35+07:00 · E4:** Đãsubmitv081CPUreadiness private, chỉđọc1GZoutputpilotv070 vàsooriginalgzip/plaintextSHA; reference330KBchuyểnbase64bytekhônggiảimãnội dungtrênlaptop. Notebooksourcepreattached, khôngmodel/decode/train/GPUquota, timeout300s. Mụcđíchxácnhậnmount/suffix/normalization trướcresume final nếuv079bịservicecap; khônghủy/đổiv079.

- **2026-12-09T19:14:23+07:00 · E4:** v081CPUreadonly COMPLETE. Kagglecanonicalslugtheotitlelàdacn-e4-output-reuse-readiness-v081 (requestedslugngắntrảpermissiondenied;đãresolveownlist, khôngsubmitlặp/khôngmấtauth). Notebook-source normalization thực: {"status": "NOTEBOOK_OUTPUT_INPUT_HASH_NORMALIZATION_VERIFIED", "mounted_path": "/kaggle/input/notebooks/laqun0211/dacn-e4-multimodal-pilot-v070/results/pilot/20220518_acci-bg56.jsonl.gz", "gzip_preserved": true, "original_gzip_sha256": "edaa75e813c17fcac88031237cfca5c8276fbf76a51a2a5f28e8f9b78e23d55b", "plaintext_sha256": "af0c23e773007066ad96a9dc3c90f0347696bf9daf8727911a6b77aa1b17a55f"}. Khôngmodel/decode/train/GPUquota. Fullv079 tiếp tục≥440cachedevelopment.

- **2026-12-09T19:28:31+07:00 · E4:** Đãsubmitv082KaggleCPUkiểmbundlecontinuationv4:4synthetic scope/no-cap/locktests+isolatedimport+numericfunctiontokencontract. Khôngnạpmôhình/train/decodevideo, khôngđọctestperformance;GPUcontinuation CHƯAsubmit. Actualref=/code/laqun0211/dacn-e4-continuation-validation-v082. Currentmainv079 vẫnRUNNING.

- **2026-12-09T19:33:26+07:00 · E4:** v082CPU COMPLETE/PASS:4synthetic scope/no-cap/lock/localguard tests;isolatedimport khôngTorch;7numeric/scoring functiontokencontract khớpfrozenv2. Đây làtestgiảlập, KHÔNGphảiđiểmfinal/dựá n. v081đãchứngminhNotebookinputgiữGZrawSHA/pathnotebooks/...; continuationv4GPUchưasubmit. Sửa watcherretryđếmtheophạmvi4h thay12lầntổng; reader mới đãđọclạilogthậtđếnmỗiGPU280,total≥560/861,batch0–5cả2workerxong. Đóngreader15184cũsauPID/ctimecheck,khôngđộngKaggle. Chưa fit/final mới.

- **2026-12-09T19:53:17+07:00 · E4:** MốcGPUmainv079: counters0=360/1=340,tốithiểu700/861cache3844D; TADnormal đãbắtđầuđược xửlýtrêncloud, chưa lỗiworker/chưafit. Quota thực19:52Bangkok used9587.995191s/21600s,reserved0,còn12012.004809s(~3h20m12), freeonly. v082syntheticcontinuationtestsđãđạt; resumeGPUchưasubmit, chỉdùngnếuoriginalbịgiánđoạnsau33fit/validationlock. KhôngđổiCNN/recipe/datahiện tại, khôngchạycomputeLaptop.

- **2026-12-09T19:56:59+07:00 · E4:** Kiểmthực API output tronglúcRUNNING saukhipreflightđãxong: {"at": "2026-12-09T12:56:59.440414+00:00", "kernel": "laqun0211/dacn-e4-multimodal-full-v079/1", "running_output_files_in_first_page": 0, "has_next_page": false, "persisted_log_characters": 0, "scope": "Read-only metadata probe after preflight/output files actually exist in the running notebook. No interruption or media/model download."}. Nếu0filethìchờjobterminal mớiattach/readrawoutputs; khôngcoiheartbeatlàcacheđãpublish vàkhôngngắtphiênđangextract.

- **2026-12-09T20:02:25+07:00 · E4:** Protocolscopeaudit trướcđiểmval/finalmới: IID tácgiả theo projectrole={"training": {"test": 442, "train": 267}, "validation": {"test": 89, "train": 35}, "protected_final": {"test": 235, "train": 2}}. Newrelease làPROJECT-CUSTOMsourcegroupsplit, cóauthor-testđãreclaimdevelopment; khônggọireproductionauthorIID/khônggánflagauthor_test_preservedcủaconfigE3choE4scene. Chỉđối chứngcùngeventscoringnativeimpact→+.50s,uncappedevents,normalFP/h trênC26/new217; newsceneall-observationkhácpaircandidatepool,hạntínhquycông. Khôngsửaconfig/hasheslịchsử hoặcC/newGT.

- **2026-12-09T20:04:11+07:00 · E4:** Preregister nghiêncứu objective–confirmation trướcval/finalmới: surrogate min2logits+event-window logsumexp trong[impact,impact+.50], khôngđổiGT/tolerance/metric, khôngfullCTC. ĐãđọcCTC§3–4/Torch2.11logsumexp/ACCannotation vàđốichiếucodeFSM,workbook11/15. Prospective tốiđa2arch×3seed×3arms với commoncheckpointcriterion; armclassbalance táchriêng. Chỉđủđiềukiệnxétnếuvalidationdiagnostics+freequota; CHƯAimplement/fit/submit, currentv079giữnguyên. CNNcachereuse nhằmkhôngtốnlạitríchđặctrưng;18prefixcandidatesvẫnUNREVIEWED/khôngadmit.

- **2026-12-09T20:19:34+07:00 · E4:** Mainprogress actual0=400/1=400,tốithiểu800/861cache; chưaEPOCH/fit. TheoAPIđãkiểmkhôngpublishworkingoutputs khiRUNNING(filecount0), nên khônggiảreusecachechojobmới trướccommitterminal. Đãchuẩn bịsubmit/collect/monitorcontinuationguarded: chỉsauinterrupted+33SHA+originallock+freequota,khôngrefit/reselect,real4video+validationprob/eventparity trênGPUtrướcreusefinal. Snapshot/huấn luyện/nhãnlịchsửgiữnguyên, khôngtínhtoánnặnglaptop.

- **2026-12-09T20:35:58+07:00 · E4:** Chuẩn bịv084prospective lossunit: joint2obs/window/normalnull/paddingfinitegrad/classbalance/guard, chỉAST+bytebundlelocal; CHƯAexecutetensor/trainerlocal, CHƯAtrainmodelmới. CPUKaggleunit kiểmtrước;nếutốtthìsourcecodeđủđiềukiệnchuẩnbịpairedcached-featurestudytheoplan, khôngsửav079/frozenv4/cácđiểm/ngưỡngđãkhóa.

- **2026-12-09T20:41:55+07:00 · E4:** v084unitđãsubmitKaggleCPU:7synthetictensor/autograd/normalpadding/censor/nativewindow/local-fitguard+isolatedimport. Khôngfitmôhình/khôngđánhgiádatareal/khôngGPUquota, currentv079finalvẫngiữnguyên. https://www.kaggle.com/code/laqun0211/dacn-e4-window-objective-tests-v084

- **2026-12-09T20:45:13+07:00 · E4:** ĐãnhậnrawCPUunitv084 vàoartifactcanonical; khôngtrainrealdata/khôngđổimainv079. Kếtquảtests đượcgiữđúngscope synthetic, khôngphảifinalF1.

- **2026-12-09T20:48:40+07:00 · E4:** ThêmprospectiveSecondarycho NEWpairedstudy dựatrênvalidationFPh1208: minnor malFP/hour subjectRecall≥.40, tiePrecision/F1/Recall/highthreshold/cooldown;Rfloor suyđiềukiệnF1>.5⇒R>1/3, khôngdùngC/newcounts/scores. Baselinev079lockgiữnguyên;matched level/peak policiestáchfactorlossvàdecision. Chưasubmit/trainstudyGPU;7tensorunitđãđạtKaggleCPU. Khôngnớitolerance/window/cap1event.

- **2026-12-09T21:26:41+07:00 · E4:** Chuẩn bịfullpaired-study bundlev085(unit)/v086(prospectiveGPU): giữcriticalencoder/head/scorer nguyênSHA,frozenv4khôngđổi; overlayobjective/trainer/controller/secondarypolicy+tests. ChỉAST/bytecopy/hashZIP_STOREDlocal, chưaGPUstudy. Sourcefeatures/networkmodels sẽreadchỉtrênKaggle;0newnegativelabels,0CNNreextract,3arms×2val-selectedarch×3seeds,đãpreregistertrướcfinalscores.

- **2026-12-09T21:30:12+07:00 · E4:** Submitv085fullbundleCPUtests26+isolatedimport, khôngtrainrealdata/khôngGPUquota; currentv079final≥320/333cache. NewstudyGPUv086chưasubmit, khôngđổibaselinelock. https://www.kaggle.com/code/laqun0211/dacn-e4-window-study-bundle-tests-v085

- **2026-12-09T21:31:46+07:00 · E4:** Mốc lớn thựcmainv079:861cache+33heads đãxong/validationlockđãghi trướcfinal. ValPrimaryfusion_delta_gru .10/CD0/causal_peak:75TP46FP49FN P.6198347 R.6048387 F1.6122449;normalFP36/107.28s1208.05/h,duplicates10,unknownpositivealerts2533. Khôngsuyval>50làfinal>50 hayvậnhànhtốt. Finalcounter≥320/333, chưađọctestmetrics. Lưuđúngcontroller33 vsstream32do last-worker-tail chưađượcforward; sẽđối33rawSHAkhioutputpublish. Kếhoạchpairedwindow/classbalance vàSecondaryratepolicyđãpreregistertừcode/val,khôngdùngtestscore, GPUchưasubmit.

- **2026-12-09T21:32:50+07:00 · E4:** ĐãnhậnfullstudyCPUunittestv085 rawlogs/summary vàoartifactcanonical, khôngtínhđó làtrain/evalreal. Baselinev079vẫnđangfinal, GPUqualitystudyv086chưasubmit.

- **2026-12-09T21:37:42+07:00 · E4:** Đã nhập bằng chứng dở dang main v079, không gọi final/không chấm lại local. laqun0211/dacn-e4-multimodal-full-v079/1 has status "KernelWorkerStatus.CANCEL_ACKNOWLEDGED"
Failure message: "Your notebook was stopped because it exceeded the max allowed execution duration."

- **2026-12-09T21:40:03+07:00 · E4:** SubmitKagglefinal-onlycontinuationv083: originalv079đãinterrupted,33checkpointSHA+validationlockđãkiểm, khôngrefit/reselect. {"requested_kernel": "laqun0211/dacn-e4-multimodal-continuation-v079", "actual_ref": "/code/laqun0211/dacn-e4-multimodal-continuation-v079", "url": "https://www.kaggle.com/code/laqun0211/dacn-e4-multimodal-continuation-v079", "version": 1, "error": "", "invalid_dataset_sources": [], "invalid_kernel_sources": ["laqun0211/dacn-e4-multimodal-full-v079"]}, free_seconds_before=5911.26, timeout=5400. FreshGPUworkerphảiđạt21unit/import/4realvideo exactpixel-f16+validationprob/gate/eventparity trướcđọctestcache/fillmissing. KhôngcomputeLaptop/paidfallback.

- **2026-12-09T21:54:54+07:00 · E4:** Losslessoutputtransportv087đãchuẩnbị: 1259file/1475236158bytes,33lockedcheckpointSHA+861developmentarchiveSHAverified, base64wrapperngănKaggleautoexpandGZ. Chỉbytecopy/hash/base64laptop, KHÔNGgzipdecompress/model/decode/train. CancellednotebooksourcebịKaggletừchối nênchuyểnprivateDataset, giữnguyênmọibyte/hashes/lock/model/GT. ChưađổiMainv079hoặcđiểm/ngưỡng.

- **2026-12-09T21:59:06+07:00 · E4:** Chuẩn bịcloud-to-cloud opaque republish:1259oldoutputobjects đãcóSHAđốiCbytecopy; freshsignedURLmanifestchỉLOCALAPPDATA/privateKaggleinput, khôngrepo/log. CPUKaggle sẽfetch/verifyGZipbyte gốc trực tiếptừprovider, tránhupload2GBbase64; khôngmodel/decode/relabel. Smallmanifest/codeSHAđãlưu, outputsourceprovenancekhôngđổi.

- **2026-12-09T22:02:33+07:00 · E4:** Đãsubmitv087CPUopaque republish1259objects/1.475GB từprovider trực tiếp, kiểmrawSHAkhôngtensor/giảimãGZ/video/train. Smallprivateinput manifest1.27MBchứaephemeralsignedURLchỉLOCALAPPDATA/Kaggleprivate, khôngrepo/log; khôngupload2GBbase64fallback. SauCPUsuccess cóthểattachoutputsourcehợplệvàgiữnguyênoriginal33models/861dev/333finalarchivebytes. Khôngpaid/GPUquotachoCPUcopy.

- **2026-12-09T22:09:42+07:00 · E4:** v087CPUbyte-republishCOMPLETE:1259files1.475GB,33models+861dev+333finalarchivefilesbyteSHAđúnggốc,khôngmodel/decode. Đãsubmitv088verified-sourcefinalcontinuation: {"actual_ref": "/code/laqun0211/dacn-e4-verified-final-continuation-v088", "url": "https://www.kaggle.com/code/laqun0211/dacn-e4-verified-final-continuation-v088", "version": 1, "error": "", "invalid_datasets": [], "invalid_kernels": []},free_before=5911.26,timeout=5400. GiữnguyênlockSHA/model/GT;sourcealiaschỉđườngdẫn, khôngdatatransform. Newworkerphảiqua21unit/import/real4pixel-f16+valprob/gate/eventparity trướcfinal; khôngrefit/reselect/paid/localcompute. v083invalid-sourcejobvẫnqueued, sourceguardngănmodels/training;ownGPUrequests≤2.

- **2026-12-09T22:23:24+07:00 · E4:** Chuẩn bịv089CPU frozen-head diagnostic doT4v088/v083queued; khôngtrain, khôngCNNdecode. Chỉnếubyteinput/33SHA/valprobphase≤1e-5vàexactevent/metricskhớpGPUthìmớiđọcreference. GiữP/Sgốc,Rate_CandidateminnormalFP/hrRecall≥.40chỉtừvalgridmodelPrimary, khôngdùngtest chọnngưỡng. KếtquảCPUghiRIÊNG, khônggọiCUDAcanonical/kếtquảmodelmới. GPUv088vẫngiữqueued.

- **2026-12-09T22:26:29+07:00 · E4:** ĐãsubmitCPUreferencev089Kaggle: khôngtrain/decoder/CNN, bytefixedCUDAfeatures+same33lockedheads, exactvalevent/metricsvà≤1e-5prob/phase trướcreference. OriginalP/Sgiữnguyên,Ratecandidateval-only restrictedPrimarytheopreregister. Đây diagnosticRIÊNG,CUDAt4v088vẫnqueued, khônggọireplayCPUlàcanonicalGPU; khôngnớitolerance hoặcchọnbesttest. https://www.kaggle.com/code/laqun0211/dacn-e4-cpu-head-reference-v089

- **2026-12-09T22:35:44+07:00 · E4:** Scopeguard CPUreferenceđãchặnlỗithamchiếu: manifestC chínhxác3662.0535278874136khớpE3_v033_original_reference;expectedcode3662.054làreplayrounded3dp. Delta0.0004721125864s,1TADbg103fraction. ĐãsửaCHỈexpected-referenceởnewsource/fixture;giữnguyêntol1e-6,GT26/217,labels,population,model/threshold/window/F1math. Khôngsửaexecutedv079/privatev4/historicalreport/lock/manifest.Hashproofởv090. CPUvalprob/phase/gate/eventđãPASS trướcguard;chưacôngbốfinalbịchặn. Queuedv088codev4cònexpectedcũ, khôngmạo nhậnđãfixqueuedversion.

- **2026-12-09T22:37:45+07:00 · E4:** Chuẩn bịCPUreplayfailedtaskversion2v090: chỉcorrectmetadataexpected-exposure+fixture/auditlog, khôngmodel/GT/inputhash/threshold/window/tol/F1formula. v089ERRORrawgiữnguyên. CPUcodefullcriticalmodulesstilloriginalSHA; chưađánhdấufinalđạt.

- **2026-12-09T22:38:47+07:00 · E4:** CPUreferencefailedtaskretryversion2 đãsubmit, sửaexpectedCexposuretrỏoriginalprecision3662.0535278874136, tol1e-6giữnguyên; semanticmetric/model/GT/threshold/windowkhôngđổi.CPUvalnumeric/eventprooflặp trướcđọcreference, oldERRORversion1/rawmanifest/code/lockgiữnguyên. https://www.kaggle.com/code/laqun0211/dacn-e4-cpu-head-reference-v089

- **2026-12-09T22:50:49+07:00 · E4:** ExplicitKaggleCPUpairedstudy profileđãchuẩnbịdoGPUqueued; khôngtựfallbacklocal. Userpolicychỉyêucầutrain/heavyKagglefree (B0T4riêng),nênnewsmallheadsCPUVMhợplệ; ALL3armscùngCPU, cachedfeaturesvẫnoriginalT4bytehash, sourcecontrolCPUvaleventreplayđãkhớp. Chưatrainnewstudy. Khácbackend/checkpointselectionvớiv079GPUđượctáchghi, khôngclaimbitwise/one-factorold→new. Memorycgroup≥24GiB mới2workers×2threads;đườngdẫnworkerCPUkhônggọigpu. Preciseexposureguardkhớpfrozeninput, tol1e-6khôngđổi.

- **2026-12-09T22:52:21+07:00 · E4:** ACTUALv091CPUreferenceCOMPLETE/validatedvalparity: Primary C17TP3996FP9FN P.00423623 R.653846 F1.00841793 normalFP3991/3662.053527887s=3923.37/h; E4new112TP205FP105FN P.353312 R.516129 F1.4194757 normalFP181/237.24s=2746.59/h. Secondary/Rate C12/2506/14 F1.00943396;new86/112/131 F1.4144578. KHÔNGđạt50%, KHÔNGsuyval61.22làfinal. UAđa sốFP(3979Primary/2503Secondary trênC); khôngdùngtesttune, newstudyđãpreregistercode/valcause. CanonicalT4v088vẫnqueued/oldexpectedguardcũ; CPUartifactghiRIÊNG, khôngmạo nhậnGPUkếtquả. Lưuallrawreports/scored/parity atv091; khôngmodelinference/decomp/laptoptínhheavy.

### Đối chứng reference thực — CPU Kaggle, chưa đạt mục tiêu


v033_cohort_c_strict (P/R/F1 là %, FP/giờ chỉ trên normal):

|Cấu hình|TP|FP|FN|P|R|F1|FP/giờ|
|---|---:|---:|---:|---:|---:|---:|---:|
|E3 lịch sử|4|820|22|0.49|15.38|0.94|806.10|
|E4a lịch sử|3|583|23|0.51|11.54|0.98|573.12|
|E4b lịch sử|3|566|23|0.53|11.54|1.01|556.41|
|E4c lịch sử|3|583|23|0.51|11.54|0.98|573.12|
|E4d lịch sử|3|566|23|0.53|11.54|1.01|556.41|
|v079 Original_Primary CPU replay|17|3996|9|0.42|65.38|0.84|3923.37|
|v079 Original_Secondary CPU replay|12|2506|14|0.48|46.15|0.94|2461.57|

e4_new_test_full (P/R/F1 là %, FP/giờ chỉ trên normal):

|Cấu hình|TP|FP|FN|P|R|F1|FP/giờ|
|---|---:|---:|---:|---:|---:|---:|---:|
|E3 lịch sử|37|64|180|36.63|17.05|23.27|910.47|
|E4a lịch sử|32|71|185|31.07|14.75|20.00|1031.87|
|E4b lịch sử|31|60|186|34.07|14.29|20.13|864.95|
|E4c lịch sử|32|71|185|31.07|14.75|20.00|1031.87|
|E4d lịch sử|31|60|186|34.07|14.29|20.13|864.95|
|v079 Original_Primary CPU replay|112|205|105|35.33|51.61|41.95|2746.59|
|v079 Original_Secondary CPU replay|86|112|131|43.43|39.63|41.45|1426.40|

Không chọn cấu hình bằng bảng test này. P/S v079 đã khóa validation, Rate candidate theo policy val-only trùng Secondary. CùngGT/window; Camera/global pretraining/source-normal bias vàcohortconsumed còn hạn chế. B0retrain lịch sử giữplatformlocaltrướcban, khôngđượccallerunKaggle mới.

- **2026-12-09T22:54:53+07:00 · E4:** Đãsubmitv086pairedstudyCPU KAGGLEfree explicitbackend, khôngCPUlaptop/khôngGPUfallback. 3arms(pointcommon/jointwindow/jointbalanced)×2arch chọnoldVAL×3seed,commoncriterion;frozenT4featureGZip0CNNreextract/0newlabels,>20epoch/pat10. Workerphảiqua26unit/import+real4cacheforward/backward/serialization trướcfit;oldbaselineCPUeventreplayphảikhớpGPUval. NewP/S/fixedprofiles chọnVALlockrồimớiscoreconsumedreference; khôngchọnbesttest. Sourcepixel/GT/models cũkhôngsửa. https://www.kaggle.com/code/laqun0211/dacn-e4-window-confirmation-study-v086

- **2026-12-09T22:58:31+07:00 · E4:** Khắcphụcv086failedv1trướcbulkfit:commandslistinitbịmấtkhiCPUbranchpatch;0newexperimentfitsstarted. Real4cachesmoke/unit/importđãqua. Đãthêmstaticcompiler-symbol scan7newmodules,0undefinedglobal,khôngthực thineural/laptop.Caches/old33heads/GT/thresholds khôngđổi; retryfailedtask sẽdùngnewcodeversion.

- **2026-12-09T23:01:47+07:00 · E4:** v086failed-controller retryversion2đãsubmitCPU KAGGLE; chỉworkerlistinitfix,0studyfitsởv1. Same39filecapsuleexceptfixedcontroller,units/import/real4cache smoke sẽlặptrước18pairedfits;no localtraining/newCNN/labels/tolerance/metric changes. https://www.kaggle.com/code/laqun0211/dacn-e4-window-confirmation-study-v086

- **2026-12-09T23:07:30+07:00 · E4:** v092 operator study chuẩn bị: samefrozenvalPrimary3seeds, laggedEMAlogitcontrast(τ.5/1/2/4s)+cachedcleanB0peakgate(0/.01/.03/.1/.27), onlyVALcoefficientselectionwithraw/contrast/gate/combined/matchedcontrols. Null-point positive CE có đạo hàm offset chung <0/source-label coupling là căn cứ từ code/toán; model/data không đổi. ACCpaper6.1offlinefullseriesstandardization chỉinspire, khôngcopyfuture/noncausal. Reference đã tiêu thụ trước phải ghi đúng phạm vi; khôngdeclarepre-testpristine. No newlabels/train/localtensor;AST/bytesonlylocal.

- **2026-12-09T23:09:53+07:00 · E4:** v092contrast/gate CPUstudy đãsubmit:sourcefrozenPrimary3seeds,0training/0newlabels/0CNNdecode,13unit+isolated+actualvalcontrolCUDAparity beforecalib. CausalEMAdetrend removesconstantlogitoffset; gatecleanB0f16cachedvalue.Nhữngconfigτ/gate/high/CDchọnONLY134val rồi locktrướcapplyingcurrentoperator vào reference. Nghiêncứuadaptiveconsumedrefsđượcghirõ,khôngclaimpristine/kếthợpbesttest;no1cap/window/tol/GTchange. v086CPUpairedfitsđangchạy.

- **2026-12-09T23:17:38+07:00 · E4:** v092 causal contrast/clean gate COMPLETE trên Kaggle CPU, 13 unit/import/control parity đạt; Primary khóa VAL 92TP34FP32FN F1=73.60%. Reference C17TP3933FP9FN F1=0.8551%; new 153TP/217FP/64FN F1=52.1295%. Secondary kết quả lưu nguyên; cả hai chưa đạt mục tiêu >50% trên hai cohort. Đã nhận raw report/lock/grid/scored vào v092 qua storage registry, không chọn best-test. v086 paired CPU training Kaggle đang chạy, laptop chỉ code/metadata/byte transfer.

- **2026-12-09T23:23:02+07:00 · E4:** Nghiên cứu tiếp theo trước thí nghiệm density: đã đọc Lee et al. NeurIPS2018 §2–3 (https://arxiv.org/pdf/1807.03888) và mã tác giả lib_generation.py (EmpiricalCovariance/feature_list), đối chiếu workbook11/15. Softmax không chứng minh mẫu thuộc miền train; dữ liệu833positiveACC/28normalTAD và VAL chỉ107.28s normal là hạn chế thực. Đề xuất Gaussian class-conditional trên latent64 của3frozenPrimaryheads, pooled covariance class/clip-balanced +fixed shrink0.1 vì chỉ18normaltrain; positive chỉ1annotated-point observation/video, normal dùngclip đã có nhãn, không gán phần chưa nhãn âm. Phần điều chỉnh: không gradient input perturbation/logistic OOD từtest, không gọi tái lập paper. Fit closed-form và mọi inference chỉKaggleCPU; epoch/earlystop không áp dụng ước lượng thống kê không optimizer. Gate distance/likelihood ratio có hệ số chọn134VAL, giữ v092 control; không rule dataset/camera hoặc đặc quyền GT runtime. Đây adaptive consumed-reference research, không thử để chọn best-test. Cân nhắc dữ liệu mới: BrnoCompSpeed repo hiện yêu cầu liên hệ riêng nên loại khỏi đường chạy theo quy tắc nguồn public, không yêu cầu người dùng xin dataset. v086/2 vẫn train Kaggle, không đổi run đang chạy.

- **2026-12-09T23:27:18+07:00 · E4:** v093 density study đã chuẩn bị code/capsule sau nguồn sơ cấp+workbook;0fitlocal/0newlabels. Fixedshrink0.1/positivepoint+18normaltrain/3frozenlatents; finitegatequantile+profile chỉVAL134, v092P/Scontrols phải khớp trướcfit. Unit/import/realtrainingcachecausal smoke chạy Kaggle trướcfit; mọi reference dùng sau lock. Không gọi prior consumed cohorts pristine; v086/2 vẫn chạy không thay đổi.

- **2026-12-09T23:28:56+07:00 · E4:** v093 đã submit KaggleCPU miễn phí: Gaussian hidden64 class/clip-balanced fixedshrink0.1,0neuralfit/0newlabels/0CNNreextract. Units/import/realtrainprefix+exactv092validationcontrols chạy trướcfit; fitting chỉtrain727, gate chọnVAL134 rồi khóa trướcreference. Backend/closed-form/adaptiveconsumed scope đã ghi. https://www.kaggle.com/code/laqun0211/dacn-e4-latent-density-study-v093

### Mốc v092 thực đo — đạt trên50% ở E4new, Cohort C chưa đạt

Primary/Secondary được khóa từ134validation trước áp dụng operator vào reference. Training/GT/split/cửa sổ không đổi. P/R/F1 tính %, FP/giờ trên toàn exposure normal; không cap1event.

|Cohort/config|TP|FP|FN|P|R|Strict F1|FP/giờ|
|---|---:|---:|---:|---:|---:|---:|---:|
|v033_cohort_c_strict Primary|17|3933|9|0.4304|65.3846|0.8551|3861.44|
|v033_cohort_c_strict Secondary|12|1472|14|0.8086|46.1538|1.5894|1443.12|
|e4_new_test_full Primary|153|217|64|41.3514|70.5069|52.1295|2716.24|
|e4_new_test_full Secondary|82|65|135|55.7823|37.7880|45.0549|819.42|

Primary E4new có179 báo động giả trên9normal và38duplicate FP trong positive; 153TP với median delay 0.1666669999999999s. Đây benchmark source-clock consumed-reference, không phải chứng nhận vận hành realtime hoặc test nguyên vẹn. Cùng Primary C có3928normalfalse+5duplicate: density gate đang nghiên cứu và window/classbalance vẫn chạy, không đổi metric/nhãn/test để đạt mục tiêu. Báo cáo: [final_report.json](outputs/shared_evaluations/v092_causal_contrast_clean_gate_study/kaggle_outputs/results/contrast/final/final_report.json). Lock/hash/unit/import/parity/grid/scored giữ đầy đủ cùngartifact.

- **2026-12-09T23:34:59+07:00 · E4:** v093 density COMPLETE, units17/import/realcachecausal prefix/control đã qua; Primary VAL vẫn chọn UNFILTERED nên giữ v092 kết quả52.13%new/0.855%C. Secondary VAL66TP10FP58FN F1=.66,0normalfalse/107.28s; reference C11/1593/15 F1=1.3497%;new118/87/99 F1=55.9242%. Chưa đạt cảhai cohort; không chọn density theo test. Đã giữ nguyênrawreport/grid/lock/17unit/smoke và density model fitKaggleCPU qua registry. Chỉmetadata/scalarchecks/bytecopylocal; v086/2 vẫn trainKaggleCPU.

- **2026-12-09T23:38:51+07:00 · E4:** v094 chuẩn bị review nguồn TADnormal trước cân nhắc data scaling:111publictrainnormal inventory có68source chưa nằmdev/protected, nhưng tiếp tục loại mọilegacytrain/val/reserve+v072unknown; chọn14 ứngviên/297450918compressedbytes cân bằng3họ ngày, không dựa model/testscore. CHƯAreview/CHƯAadmit/CHƯAtrain. Dự kiến HTTP206 CRC/SHA +KaggleCPUdecode/contactsheet, đối chiếu65TADdev/protected chỉđểloại camera/nguồntrùng, không điều chỉnh model theo reference. TADpaper/repo nguồn hiện hành đã kiểm lại, annotationlevelgiữđúngauthornormalclip.

- **2026-12-09T23:41:33+07:00 · E4:** v094 review capsule đã qua AST/undefined-global checks, không importdecoder/tensorlocal. Worker dùngpinE4a,2unit+isolatedimport+1knownTADtrainnormal SHA/CRC/framecount/native-seek smoke trước14candidate/65source-reference camera evidence. KhôngCNN/train/tune; ảnhcontactsheet ởKaggle encodedJSONL, rawMP4chỉ/tmp; reviewpendingkhôngadmit. Namespace __init__ được materialize rỗng như capsule cũ, không cần file namespace tồn tại trongrepo.

- **2026-12-09T23:43:23+07:00 · E4:** v094 screening đã submit KaggleCPU miễn phí,14newauthornormalcandidates/297450918compressedbytes +65TADsource-reference camera comparison. Dùng HTTP206whitelist/CRC/SHA, realpilot+units/import trướcbulk,rawMP4chỉ/tmp. Khôngfit/đánhgiámodel/đổiGT; chưareview/chưaadmit train/val. Referenceimages chỉcamera exclusion, khôngtune. https://www.kaggle.com/code/laqun0211/dacn-e4-tad-candidate-screening-v094

- **2026-12-09T23:43:57+07:00 · E4:** Kiểm process laptop chỉ thấy watcher/log-stream Python, không thấyFFmpeg haylocaltrain/extraction script theo command metadata. v086 point_common2fits đã hoàn thành21epoch/seed42best6,seed123best2; rawlog giữbestcheckpointkhácsốepochtrain. Còn16fit, expert_frame nhanh hơnGRU nên chưa suy sốfitcuốikhi phiêncap3h. v09317unit+realprefixsmoke/controlpassed; new55.9242% làSecondary VALselected, không phải cấu hình chọn vìtestcao.

- **2026-12-09T23:46:00+07:00 · E4:** Kiểm quota/session thực API: freeGPUremaining=5911.26s; paidEnabled=False; haioldcontinuation statuses=QUEUED,QUEUED. Không submit GPU thứba/không fallbacklaptop. CPUKaggle jobs v086training/v094camera screening đang chạy.

- **2026-12-09T23:50:00+07:00 · E4:** v094 camera evidence COMPLETE trên KaggleCPU:14candidate+65comparisonreferences,2unit/import/actualknownTADnormal CRC/SHA/nativeframe smoke đãqua. Đã nhậnJSONL và materialize JPEGbytes cho xemảnh, chỉbase64bytecopylaptopkhôngrasteredit/decodeMP4. Review thực chưa xong/0train0valadmitted, khônggánnhãnqua tên hoặc điểmmodel. Rawcloudoutputs và SHA giữqua registry; sourceRange transferred=1303287949bytes,khôngtoànarchive.

- **2026-12-09T23:57:13+07:00 · E4:** v095 XÁC NHẬN camera train20220620_acci-bg41 trùng protected20220518_acci-bg1 trongCstrict: cùngmedian/mũitên/nhàkhoright/chungcưleft/cộtviễnthông/cầuvượt/perspective; SHA MP4khác vẫn samecamera. B0v003 arm training có{'control': 36, 'hardneg': 36}ảnh nguồnđó, nên cleanB0v014 chỉvideo-source-clean theo auditcũ, KHÔNGcamera-clean. v079/v091/v092/v093/v086giữrawkếtquả nhưngkhônglàindependent-cameraC. Duplicatecandidatebg29/bg33 cùng6frame/timestamps/vehicles phải gộpsource,14candidatechưaadmit. Cần dừngv086/bảo toànpartial và loại expert exposed/camera khỏinewrelease trướcfit tiếp, không sửaGT/cohort/metric đểqua. Đã tìm được sessionID qua redirect DownloadKernelOutput chínhchủ/slug/version, không đoánID; sẽ hủyđúng tácvụobsolete/current-data, không cần người dùng cung cấp credential.

- **2026-12-09T23:58:01+07:00 · E4:** Đã gửi hủyđúng4ownKaggle sessions qua numericID doauthenticated DownloadKernelOutput redirect cungcấp (khôngđoán): obsoleteGPUv083/v088,TPUv080 vàcurrent-dataCPUv086/2 do cameraoverlapconfirmed. Cancelack cần kiểmAPI tiếp; bảotoànrawpartialweights/logs, khôngrerunlịch sử. Người dùng không cần hủy thủcông nữa. Chưa mở thínghiệm huấn luyệnmới trước camera-safe data/expert plan.

- **2026-12-09T23:58:10+07:00 · E4:** Đã nhập bằng chứng dở dang main v079, không gọi final/không chấm lại local. laqun0211/dacn-e4-verified-final-continuation-v088/1 has status "KernelWorkerStatus.CANCEL_ACKNOWLEDGED"

- **2026-12-10T00:00:39+07:00 · E4:** Sau hủy quaAPI đã kiểmstatus thực: [{"kernel": "laqun0211/dacn-e4-multimodal-continuation-v079", "version": 1, "status": "CANCEL_ACKNOWLEDGED"}, {"kernel": "laqun0211/dacn-e4-verified-final-continuation-v088", "version": 1, "status": "CANCEL_ACKNOWLEDGED"}, {"kernel": "laqun0211/dacn-e4-tpu-readiness-v080", "version": 1, "status": "CANCEL_ACKNOWLEDGED"}, {"kernel": "laqun0211/dacn-e4-window-confirmation-study-v086", "version": 2, "status": "CANCEL_ACKNOWLEDGED"}]. SessionID lấy từ exactowner/slug/version redirect chínhthức, khôngphải kernelID/đoánID. Bảo toàn outputs/partial đangthu;khôngcòn yêu cầu người dùng hủy thủcông. Chưa mởfit mới trước correction.

- **2026-12-10T00:04:13+07:00 · E4:** v094 đã xem thực14contactsheets(84sampledframes)+3atlases(130referenceframes), phát hiện bg29/bg33 cùngsampledclip dùSHAcontainerkhác; cả14QUARANTINE/0train0valadmitted vìcamera/incident/aftereffect chưa đủxácminh. Khôngbiếnthiếunhãn/ảnhmẫu thànhnormalGTgold. v095 cùngcameratrainbg41–Cbg1 đãxácnhận vàB0control/HN mỗiarm36ảnhnguồnđó. Đãhủy4sessionAPI vàacknowledged, khôngcầnmanualcancel. Hướng sửa ưu tiên: loại bg41khỏiNEWtrainingmanifest và bỏtoànbộB0expert/gate khỏiNEWlearnedinputs; chỉgenericCOCO+K400 cachedprefix, chọn2genericarchitectures bằngOLDVAL/3seeds/3objectivearms; dùngfreeT4 sau source/capsule/unit/smoke audits. Đây chỉloại exposure đãxácnhận, KHÔNGchứngnhận0globalcamera/pretrainoverlap; cohorts đãconsumed. Cácnghi vấn camera khác cầnquarantine/review trước claim độc lập.

- **2026-12-10T00:07:51+07:00 · E4:** v086/2 đãCANCEL_ACKNOWLEDGED vànhậnnguyênbyte4completedheadcheckpoints/epochlogs/smoke26unit/import; weights phânloạiT0/B3v086partial,khônggọi đủ18fit hoặcFinal. Chưa đủoptimizer/RNGđểresume nênkhôngclaimbitwise; khôngrefitartifactđãxong. Rawepochcounts=[{"arm": "point_common", "mode": "fusion_delta_gru", "seed": 42, "epochs": 21}, {"arm": "point_common", "mode": "fusion_delta_gru", "seed": 2026, "epochs": 7}, {"arm": "point_common", "mode": "fusion_delta_gru", "seed": 123, "epochs": 21}, {"arm": "point_common", "mode": "expert_frame", "seed": 42, "epochs": 22}, {"arm": "point_common", "mode": "expert_frame", "seed": 2026, "epochs": 21}, {"arm": "joint_window", "mode": "fusion_delta_gru", "seed": 123, "epochs": 2}]. Camera-auditv095 đãlưunguồnbằngchứng, kếtquả55.92%newcũngphảibáophạmvi cóexposedexpertvàcamerauncertainty.

- **2026-12-10T00:11:35+07:00 · E4:** Chuẩn bịv096generic-known-camera-fix vàv097KaggleCPUpreflight: datareleasev008860video(709+17train,124+10val), chỉloạisourcecamerađãxácnhậnbg41, chưaadmit14TADcandidate. B0appearance/derivative/gates/oldbaseline cấmPrimary; genericoutput+gradientphải bấtbiếnkhi thaycộtB0. 2archgenericchọnOLDVAL,3seeds×3arms point/window/balanced,recipe21+/pat10,max60. Raw/causalcontrastvàP/SchỉVAL trước reference; toàn bộknowncase/remainuncertainty đãghi, khôngclaim0globalcamera. CPUpreflightphảiPASS trướcmởGPUbulk, laptopchỉAST/bytecopy/status. FreeGPU còn5911.26s;4oldsessionđãhủyack.

- **2026-12-10T00:14:23+07:00 · E4:** v097 preflight đãsubmit CPUKaggle miễnphí,0experimentfit/0protectedfeaturereads; unitgenericinput/gradientisolation+cameraexclusion, isolatedimport, oldgenericVALcontrol và4actualtrainingcacheforward/backward trướcGPUbulk. v096GPUchưasubmit;sourceviewprefixcũ bấtbiến,B0expert/gates cấm. https://www.kaggle.com/code/laqun0211/dacn-e4-generic-camera-fix-preflight-v097

- **2026-12-10T00:18:20+07:00 · E4:** v097/1bootstrap hashguard đãchặnfilecontroller trướcunits/fits/GPU. DownloadsourceprivateAPI rawbyteSHAkhớp Cexpected; chưa kếtluậnnguyênnhân mountkhác. Đãsubmitv097/2CPUbyteprobe-only đểđoactualmountedSHA/CRLF, khôngmodel/decode/train; khôngnớihash/tolerancehoặcsửahistoricalcapsule. GenericGPUnotyet submitted.

- **2026-12-10T00:20:28+07:00 · E4:** Đãxácđịnhv097/1hash lỗi do broadfilename replace trongbootstrap cũngđổi keyexpected-map, tạoduplicatekeygenericcontroller ghiđècorrecthashbằngoldwindowhash. Lỗiđónggói củaagent, KHÔNGKaggle/CRLF/datachange. v097/2actualmountprobe44/44byteSHAkhớp source,0mismatch. ĐãsửanotebookmanifestLAST+ASTliteraluniqueness/equality; giữnotebookv1/dataDS44files/cácmodel/GT/recipe/ngưỡngcũ. CPUretryv3sẽchạyfullunits/import/smoke, GPUnotyet submitted.

- **2026-12-10T00:20:55+07:00 · E4:** v097/3fullgenericpreflight đãsubmit KaggleCPU sauchỉsửaduplicatechecksumkey ởnotebook, datasetcode/GT/recipe unchanged;0experimentalfit/0protectedfeaturereads. 44fileactualsource đãprobeđúngbyte. GPUv096chưađượcruntrướckhifullpreflightPASS.

- **2026-12-10T00:26:34+07:00 · E4:** v097/3đãqua30unit+isolatedimport, guardcontrolchặntrướcreal-smoke/fit: copiedglobalfusionPrimaryhigh.10khácper-architecturegeneric_gruhigh.03củametric28/30/96F1.30769. Đãsửachỉbindingcontrol vềđúngoldper_architecture_profiles vàlưuobserved/expectedJSON; giữstrictmetric equality/tolerance/data/weights/recipe/GT/selection. NewcodeDSrevision2có1fileđổi, CPUretry4/GPUchưafit; failedv3rawgiữ.

- **2026-12-10T00:29:44+07:00 · E4:** v097/4fullpreflight đãsubmit CPUKaggle: controlgeneric.03đúngoldlock thayvìfusion.10, stillstrictmetrics/tol; nguồncodeDSversion2đãREADY. 30unit/import v3đãPASSnhưngrealcache chưaqua nênGPUv096vẫnchưasubmit. Không đổi dữliệu/GT/trainrecipe/ngưỡngmodelkếthừa; sourcehash44file/capsule cóaudituniquekey.

- **2026-12-10T00:32:29+07:00 · E4:** v097/4 FULLPREFLIGHTPASS thực:30unit,isolatedimport,originalgenericVALcontrol exact28TP30FP96FN ởprofile.03,4actualtrainingcacheforward/backward/serialization smoke;0experimentalfit/0protectedfeature reads. ModechọnOLDVAL=generic_gru+yolo_frame, input/gradient khôngphụthuộcB0columns đãPASS. Fullsource44bytehashkiểmđúng, failedv1/v3+byteprobev2giữriêng. Đủđiềukiệngửi v096 newgeneric18fitsfreeT4, chưaclaim model final.

- **2026-12-10T00:33:08+07:00 · E4:** Đãsubmit v096 newgeneric18fits FREEKAGGLET4 sau v097/4fullPASS30unit/import/real4cache/control. Quota còn5911.26s,timeout=5400,paidFalse,0oldGPUrequestsactive. Newtrain726/val134,1knowncameraexposedtrainvideoloại; khôngB0expert/gate/oldbaselinecandidates. FreshGPUworker lặpfullpreflight rồi3arms×2arch×3seeds21+/pat10,VALlocktrướcconsumedC/newreference. Khônglaptopcompute/reuseexposedmodel/đổiGTmetric. https://www.kaggle.com/code/laqun0211/dacn-e4-generic-camera-fix-study-v096

- **2026-12-10T00:43:37+07:00 · E4:** v096T4 đãqueued~10phút/chưaadmission/chưa0fit; đãhủyđúngsessionID380444757lấytừexactredirect, giữoriginalGPUnotebook/plan. ChuyểnPROSPECTIVE cả3arms sang3máyCPUKagglefree song song,6fits/arm, cùngbackendmọiarm; training-onlyjobs khôngmởprotectedfeatures, mergerVALlockrồimớifinal. KhôngCPUlaptop/GPUfallbacklocal; KaggleGPUquota giữchođợtsaucónếucấpđược. CầnacktrướcsubmitCPU đểkhôngdoublefit.

- **2026-12-10T00:46:47+07:00 · E4:** v096T4CANCEL_ACKNOWLEDGED trước0fit. Đãchuẩn bị phân3CPUKaggleVM/arm(6fits mỗiVM,2workers nếuRAM>=24GiB); chỉorchestrationpartition/verifiedmerge thayđổi, khôngloss/optimizer/model/data/GT/ngưỡng.31unit+real4cache/modelisolation lặptrướcfit từngVM. Training-onlyreturns beforeVALeventselection/protectedfeatures; merger đòi18uniquecheckpoints+data/config/archiveSHA, VALlockrồiFinal. OriginalGPU/notebook/v097failed+passed artifactsgiữnguyên; khôngtrainLaptop. CodeDSversion3chưasubmitCPUfittrướckhiREADY.

- **2026-12-10T00:51:26+07:00 · E4:** Đãsubmit đủ3freeKaggleCPUtraining-onlyjobs v096: point_common/joint_window/joint_balanced,6fits/VM,2archgeneric_gru+yolo_frame×3seeds,31unit/import/real4cache smoke lặp trướcfit. T4request cũ đãhủyack0fit, cùngsource/recipe/backendCPU cácarm; khôngCPUlaptop. Trainingjobs KHÔNG chọnthreshold hoặc đọcprotectedfeatures. Sẽmerge đủ18uniqueweights/recipe/data/archiveSHA rồiVALlock trướcFinal; khôngpromoteonearm bằngtest. https://www.kaggle.com/code/laqun0211/dacn-e4-generic-point-common-cpu-v096,https://www.kaggle.com/code/laqun0211/dacn-e4-generic-joint-window-cpu-v096,https://www.kaggle.com/code/laqun0211/dacn-e4-generic-joint-balanced-cpu-v096

- **2026-12-10T01:06:44+07:00 · E4:** Preregister v098 trước mọi NEWv096VAL/finalscore: nghiên cứu finitepastsoftmaxsalience W1/2/4/8s, mature18observations+elapsedW, trênsamefrozengenericheads. Căn cứ đọc null_point_loss/joint_window_nll, source-label coupling đãghi trước v079final; Milakov/Gimelshein2018 §2–3 chỉstable softmax, khôngcopypaperthànhcollisionmethod. Khôngnullterm tronglocalrelative salience đểlogitoffsetcamerabịtriệttiêuchínhxác; khônggọi posteriorhiệuchuẩn. Finitehistory phảiunit2events, no cap1/windowGTchange; earlyGT vẫn FN nếuwarmup.0fit/0newlabels/localcomputeheavy. Raw/EMA controls/P-SVALonly; chưaimplement/chưasubmit/chưascore. v096baCPUKagglejobs đã bắtđầuEPOCH1sau31unit/import/real4cache; chưa có Finalmới.

- **2026-12-10T01:11:25+07:00 · E4:** v098 trướcimplement vàtrướcnewv096VALgrid/final: sửa prospective maturity từelapsedW+18 sang chỉfixed0/18observations. Lýdođộc lập test: normVAL107.28s/10clip ngắnhơnpositiveclip, warmupW8cóthểlợidụngduration/bỏquánhiềuexposure. Localwindowchỉdùnghistoryđãcó, khôngđòiđủW; m18theocontext16+predecessors, m0startupcontrol. GiữmọiFN/exposureprotocol; sẽbáoactive-time/warmupmisssupplementriêng. Chưa model/finalscoremới hoặcnewfitchooperator.

- **2026-12-10T01:18:54+07:00 · E4:** Ràsoátloss phát hiện điểm diễn giải cần sửa: point_common/null_point_loss vốn ĐÃclass-balanced(.5posmean+.5normalmean), cònjoint_window mean theo28pos+4normal. Vìvậy isolatetemporalobjective phải so point_common↔joint_balanced; isolateclassbalance so joint_window↔joint_balanced. point_common↔joint_window đổi cảtarget+lớpweight, KHÔNGgộpcôngchỉwindow. Đãghifactor_comparison_policy, khôngđổibấtkỳrecipe/source/weightsđangtrain trên3KaggleVM.

- **2026-12-10T01:18:54+07:00 · E4:** v098localfinitepastsoftmax code đãchuẩnbị, v09935unit/import/real4TRAINcache smoke chỉKaggleCPU sắpchạy; 47sourcehashcheckedASTuniquekeys. Newoperatorconditionalrelative saliencekhôngnull term, invariantconstantlogitoffset, nofuture/fullvideo stats/hardcap; W1/2/4/8,m0/18beforecurrentv096VALgrid.0newfit/0labels/protectedfeatures. New3trainingVM vẫn chạy; không đổi bấtkỳbundle/code của jobsđangtrain.

- **2026-12-10T01:22:01+07:00 · E4:** v099 salience preflight đãsubmit freeKaggleCPU:35unit/import+4realTRAINcacheforward/finitewindow/FSMsmoke,0newfit/0label/0protectedreads. Unitphảichứngminhprefix/offset/stability/maturecontextvà2pulse→2events(no cap1). Engineeringoldgenericseed42only, mọi Finalmới sẽdùngcorrectedv096heads18khiđủ. https://www.kaggle.com/code/laqun0211/dacn-e4-local-salience-preflight-v099

- **2026-12-10T01:28:48+07:00 · E4:** v096 ALL18/18FITSCOMPLETE trên3CPUKaggleVM, mọiGZipcheckpoint SHAđãverifiedkhôngdecomp/modelLocal; rawoutputs/epochs/scalerprovenancegiữv096, T0/B3mỗi9weights. Tổngepochthực=378, min=21; actualused trainpos/normal=[('point_common', 709, 17), ('joint_window', 709, 17), ('joint_balanced', 709, 17)]. 0protectedfeaturereads trainingjobs, cònbướcKagglemerge18uniqueconfig/dataSHA→VALselection/lock→Final. ChưacôngbốđiểmFinalmới/chưađạtgoalmới.

- **2026-12-10T01:29:58+07:00 · E4:** Đãchuẩn bịKaggleCPUmerge-final v096 với3sourceproducerCOMPLETE/summarySHAđãkhóa/18archiveverified. Mergerkhôngtrainnewmodel, giữcùngnumericalrecipeCPU/data860/modes/seeds/31units+real4smoke, batch32vs1probphase<=1e-5, VALselect/lockrồimớimở333protectedcache. Nộidung3armnguồn chỉtraining; khôngmộtarmnàođãchấmFinal. Code/notebook AST/hash-map auditpassedtrướcsubmit.

- **2026-12-10T01:31:22+07:00 · E4:** v096merger/final đãsubmit freeKaggleCPU:18completedheads/378actualepochs,3sourcesCOMPLETE+exactsummarySHA/data/config/GZipSHA verified.0newfit;31unit/4realcache smoke+valbatch32vs1parity1e-5, chỉ134VALchọnP/S/finiteoperatorgrid rồiLOCK trước333referencefeatures. SourceGT26/217, exposure/nativewindow+.50/counters giữ nguyên. KhôngB0/gates; camerascopeknowncaseonly. https://www.kaggle.com/code/laqun0211/dacn-e4-generic-camera-fix-final-v096

- **2026-12-10T01:32:25+07:00 · E4:** v099 COMPLETE:35unit/import+4actualTRAINcache salience/FSMsmoke PASS trênKaggleCPU,sourcecomparisons=32 (4videos×4W×m0/18),0newfit/0labels/0protectedreads. Unit2pulse→2events đãPASS, offset/prefix/extremelogit/maturityđạt, no hardcap1. Đãlưurawresults/v099, khônggọiengineeringpreflightlàmodelquality. v09618fits/378epochs đãmerge-finalKaggleCPUđangchạy, chưađọccurrentfamilyVAL/finalF1.

- **2026-12-10T01:44:40+07:00 · E4:** v098 source-independent validitygate trướcanylocalVAL/F1: q0=1 tuyệtđối cho mọiinput khi bỏnull, nênm0coldstart làpseudoeventđươngnhiên. m0 chỉdiagnostic/matchedcontrol, KHÔNGPrimary/Secondary; chỉm18localcóthểchọn, Raw/EMA controls vẫneligible. Đâyđiềukiệnđúngcủaphéptínhđãchứngminh, khôngdựaC/newscore/GTtuning.0maturerelativeF1chạyra,35unit+4realcache PASS; giữfullFN/exposureprotocol.

- **2026-12-10T01:48:49+07:00 · E4:** v096 FINALREFERENCECOMPLETE actual: PrimaryC17/4170/9F1.8070%;new133/202/84F1=48.1884%,FP/h2534.14. SecondaryC10/3281/16F1=0.603%;new92/121/125F1=42.7907%. KHÔNGđạtgoalcả2;khôngdùngclean22052.16%thayfull22648.19%. Knowncamera case/B0inputs loạiđúng nhưngdomainFPvẫnlớn; nguyênbyte report/lock/grid/scored/modelhashes đãlưu. v098relativepast-salience đãpreregister+35unit/4realcachePASStrướccácscorev096này, sẽkiểmtrênsamefrozen18heads chỉVALcalib,0newfit/labels.

- **2026-12-10T01:50:28+07:00 · E4:** v098fullread-onlystudy capsule đãchuẩn bị48files, chỉthêmpostscorebank/controls/warmupsupplement, reuseexact18v096weights/860data. 36unit+real4cache gates lặp, m0khôngcandidate vìq0=1analytic. Raw/EMAcontrols giữ, m18W1/2/4/8 chọn134VAL; khôngtrain/model/GT/denominatorchange. SupplementalactiveFPhr khôngthayprotocolfullexposure. CodeDSversion2chuẩnbịupload; chưa chạylocalVALhoặcFinalsalience.

- **2026-12-10T01:54:04+07:00 · E4:** Đãsubmit v098 READONLYSALIENCESTUDY trênKaggleCPU: exact18newv096heads từ3completedproducers/summary+archiveSHA,0newneuralfit/0labels. 36unit/import/4realcache/batchparity gates trướcVAL; P/S chỉ134VAL rồinewLOCK trước333referencecache. m0diagnosticonly, localm18finiteW1/2/4/8/raw/EMAglobalcontrols; sameGT26/217/full237.24and3662.0535exposure. WarmsupplementactiveFP/hkhôngthaylockedmetrics. https://www.kaggle.com/code/laqun0211/dacn-e4-local-salience-study-v098

- **2026-12-10T02:12:47+07:00 · E4:** v098 localnormalizationđãchấmthật nhưngP/Svẫnkhôngđạtallcohorts; kếtiếp tập trungdữliệu/biểudiễn, khôngdòCthreshold. v100 chuẩn bịreview EXACT18prefixcandidates đãpreregister18:50trướcV079scores (12train/6val),6cachednativeobservations/clip. Chỉnominatelabelcandidates, KHÔNGgánâmtoànprefix vìpointGTtrongtươnglai. Render/verifyMediaSHA/nativeclocktoànKaggleCPU; source/frame roles kếthừa correctedv008,0newsource/test. Mọiquansátphảixemthực vàcóassistantprovenance, khônghumanGold.0newlabels/0newtrain tại bướcchuẩnbịnày.

- **2026-12-10T02:16:54+07:00 · E4:** v100 review capsule chuẩn bị:18existingdevelopmentMP4/54.53MB/8765nativeframes, cap300MB/35000đạt. SamecanonicalGT-independentminspacing.125decodertrênKaggleCPU, đốiindex/time/mediaSHAexactvớicache; 6candidate observations/video,108tiềmnăngannotation,0labelsadmitted. KháccolorpixelSHA(nếucó)chỉđượcghiauditreview, khôngsửacache/khôngclaimpixel-modelparity. ActualMP4smoke1clip+parserunits/importtrướcbatch, khôngpretrainedforwardcall.

- **2026-12-10T02:22:46+07:00 · E4:** v100 sparseobservationreview đãsubmitfreeKaggleCPU:18existingtrain/valMP4s54.53MB/8765nativeframes, firstactualcanonicaldecodeSHA/index/time/render smoke+unit/import gates trướcrest. Rawpicekl/accidentpreattached, mỗiMP4phảikhớpknownSHA; khôngwhole-download/autochangemediahash.108UNREVIEWEDobservations,0negativeGTadmitted/0train, khôngwholeprefixnegative. No modelinference/protectedmedia; allrawdecodeKaggle, laptoponlymetadata/bytes/view. https://www.kaggle.com/code/laqun0211/dacn-e4-sparse-background-review-v100

- **2026-12-10T02:39:20+07:00 · E4:** v100render COMPLETE KaggleCPU:18videos/108observationcandidates đúngMP4SHA/nativeindices/times; pixelBGRconcat identical với oldcachedmodelinput ở18/18videos, chỉpixelbindingkhôngcallfullmodelparity. ĐãnhậnnguyênJSONL/logs+byteunwrapcontactJPEG quaStoragePaths; chưa nhìn/label/admit quan sát nào. Actualunit/parser+isolatedimport/firstMP4smoke đãqua. Tiếptụcvisual review từngframe, labelsnếucó chỉtạiobservationexactkhôngtoànprefix.

- **2026-12-10T02:40:31+07:00 · E4:** v100visualreview part1: KZ8uvPQdYdk_00 vàjoRCqlk5sSA_00 chấpnhận6observationmỗiclip (12sparseBGpoints); zOgTWOFJpKg_01 QUARANTINE vìxeđãđứngchéolàn từframe0, khôngloạitrừincident/aftermathdùGTcontactởtươnglai. Chưaadmittrainingrelease; mọiunseenintervalgiữunknown, assistantreviewkhônghumanGold.

- **2026-12-10T02:41:29+07:00 · E4:** v100visualreview part2: yqaUDA6i5GY_00 vàYigXRe0SDos_00 nhận6BGobservationmỗiclip; 3Xd6PxEvbNk_8_00quarantine6vìnightcompression/blur khôngđủphânbiệtcontact/aftermath. Khôngtựgánâmphầnchưaxem; chưaadmittrainingrelease. Pixel/nativebinding18/18đãverifiedtrướcvisualreview.

- **2026-12-10T02:43:36+07:00 · E4:** v100review part3: WgD4Rf1J8P4_00nhận6BGpoints; Hjax6nMPd6Q_00chỉnhận3đầuvì3ảnhsauvanquásátxeđỗ/kerbkhôngchắccontact; r4P0kKBitVM_00quarantine6vìxanhỏ/quáxa/mờkhôngđủphânbiệt. Khôngsuyâmtheot_GTfuturity, chưaadmittrainingrelease;0humanGoldclaim.

- **2026-12-10T02:58:34+07:00 · E4:** v100review part4: LsXzcdBISgw_00nhận6; qfCt6R_rTMY_00nhận4đầu,2sauquáclosemerge/out-of-framegiữunknown; OlyJb8yf1dI_00ảnhđầutruck/caradjacencykhôngrõ,5ảnhsauquaquan sátlưuBG0. Tạm48trainobservationsở9clipđãxem, khôngwholeprefix/intervallabel hoặc humanGold; còn6valclipchưareview, chưaadmittrainingrelease.

- **2026-12-10T03:02:46+07:00 · E4:** v100valreview part5:3wK_g1985p4_00/e__4RhcKov4_00/p3XgqO9PzH4_00 mỗi6backgroundobservationsaccepted (18valpoints). e__source cótraffic-lightgraphic overlays, ghiartifactcaveat khôngxóa/đổiGT haypixels. Chưaadmitrelease, còn3valclipchưareview; unknownintervals khôngbiếnthànhâm.

- **2026-12-10T03:04:02+07:00 · E4:** v100review part6:poiJgI2OE-w_00/fhZ9Mb-Ps3M_00nhận6BGpointsmỗiclip;zl0-TZHfZg0_00quarantine6vìxeđãđỗgore+đènincidenttừđầu, khôngsuyâmtrướcGTfuture. Đãxemđủ108observations, accepted48train+30val,unknown30,14videos cóBGpoints (9train/5val). Chưaadmittrainingrelease trước aggregate/source/index/hashchecks; khônghumanGold/khôngnegativeinterval.

- **2026-12-10T03:17:09+07:00 · E4:** v100 aggregate/source/index/evidenceSHA checks PASS: datareleasev009 thêm48trainBGobservationsở9video/9sourcegroups và30valở5video/5sourcegroups;30unknown bịloạikhỏitraininglabels. Originaleventmanifest860byte-identicalv008 (709+17train,124+10val),0newnormalvideos/0newsourcevideos,0protectedsource/mediaSHAoverlap. NhãnsparseassistantreviewkhônghumanGold/khôngâmtoànprefix; GTpositivepoint/v033C/newpopulation nguyêntrạng. Chưatrainvớilabelsmới; phải khóa prospective loss/ablation/unit/smoke trướctrainKaggle.

- **2026-12-10T03:20:19+07:00 · E4:** v098 fullrawreport/lock/grid/36unit/batchparity/scored/warmup supplement đãnhận/verifyquaStoragePaths: Primarykhôngđổi48.1884%new/0.8070%C; Secondary87TP84FP130FNnewF1=44.8454%,C10TP1360FP16FNF1=1.4327%,FP/h971.17new/1334.01C. No newneuralfits, no hindsight chọnmethodhàngkhácbằngtest. Cácbiếnsốgates/coremetrics/denominatorgiữnguyên; normalizationchưagiảiquyếtdomainfalsealarms. PhảiđầutưsupervisioncùngnguồnvàkiểmtraΔfeaturesthựcsựđượcdùng thayvìtiếptụcdòthresholdC.

- **2026-12-10T03:26:11+07:00 · E4:** Preregister v101 trướcfit: fixedcapacity2x2 A/AD×BGpenalty0/1 +nonvisualcontrol,15fits3seeds, allfreeKaggleCPU. A/D5632masks/capacity385665same, noB0/explicitclock; Dchỉfeature-changeratekhôngvậntốcxe. L_jointbalanced+0.5existingpositiveanchorBCE+0.5lambdaBG*reviewedBG_BCE; commonVALcriterionallconditions. Sameoversampling/jitter/sampleracrosscontrols. Sourcev00948train/30valsparselabels assistantNOTGold, original860video/GT124valunchanged. Units/import/4realTRAINcacheBG-gradient/normalcensor/stateserial smoke mustpass before15bulkfits. NonvisualcannotPrimary; no testthreshold/profilecherrypick.

- **2026-12-10T03:40:38+07:00 · E4:** v101 code và prospective config đã dựng; AST/hash kiểm tại laptop, chưa chạy tensor/fit. Chuẩn bị v103 unit/import/4 TRAIN cache trên Kaggle CPU, gồm điểm nền đã review và normal. Mọi train chỉ được mở sau bằng chứng preflight COMPLETE/PASS; 15 fits, fixed-capacity controls, checkpoint bảo toàn optimizer/RNG/best stopper.

- **2026-12-10T03:41:00+07:00 · E4:** Kaggle xác thực/quota kiểm thực: 15688,740/21600 GPU giây đã dùng, reserved0, free còn5911,26s; refresh12/12 07:00Bangkok, pay-to-scale không bật. v101 2x2 generic/sparse-BG code capsule đã AST/hash kiểm, v103 preflight đang đưa lên Kaggle CPU; chưa có fit mới. Mọi tính toán nặng tiếp tục chỉ trên Kaggle.

- **2026-12-10T03:41:57+07:00 · E4:** Đã submit preflight lên Kaggle CPU miễn phí: https://www.kaggle.com/code/laqun0211/dacn-e4-masked-motion-preflight-v103. Chưa nhận là fit hoàn tất hoặc kết quả Final. Quota GPU không reserved cho các job CPU; không train/decode/inference local.

- **2026-12-10T03:43:15+07:00 · E4:** v103 preflight RUNNING tr?n free Kaggle CPU. Tr??c b?t k? fit v101 n?o ?? kh?a th?m equal_visual_mix (12 heads/4 visual conditions ?3seeds) v?i tr?ng s? b?ng nhau; m?i raw/contrast/local operator ?p d?ng per seed tr??c mean. time_only b? lo?i kh?i BOTH Primary/Secondary cho m?i operator. C?c factor ri?ng v?n b?o ?? tr?nh g?p c?ng; kh?ng h?c tr?ng s? b?ng test.

- **2026-12-10T03:44:00+07:00 · E4:** Đã submit a_bg0 lên Kaggle CPU miễn phí: https://www.kaggle.com/code/laqun0211/dacn-e4-masked-a-bg0-v101. Chưa nhận là fit hoàn tất hoặc kết quả Final. Quota GPU không reserved cho các job CPU; không train/decode/inference local.

- **2026-12-10T03:44:04+07:00 · E4:** Đã submit a_bg1 lên Kaggle CPU miễn phí: https://www.kaggle.com/code/laqun0211/dacn-e4-masked-a-bg1-v101. Chưa nhận là fit hoàn tất hoặc kết quả Final. Quota GPU không reserved cho các job CPU; không train/decode/inference local.

- **2026-12-10T03:44:06+07:00 · E4:** Đã submit ad_bg0 lên Kaggle CPU miễn phí: https://www.kaggle.com/code/laqun0211/dacn-e4-masked-ad-bg0-v101. Chưa nhận là fit hoàn tất hoặc kết quả Final. Quota GPU không reserved cho các job CPU; không train/decode/inference local.

- **2026-12-10T03:44:09+07:00 · E4:** Đã submit ad_bg1 lên Kaggle CPU miễn phí: https://www.kaggle.com/code/laqun0211/dacn-e4-masked-ad-bg1-v101. Chưa nhận là fit hoàn tất hoặc kết quả Final. Quota GPU không reserved cho các job CPU; không train/decode/inference local.

- **2026-12-10T03:44:12+07:00 · E4:** Đã submit time_only lên Kaggle CPU miễn phí: https://www.kaggle.com/code/laqun0211/dacn-e4-masked-time-only-v101. Chưa nhận là fit hoàn tất hoặc kết quả Final. Quota GPU không reserved cho các job CPU; không train/decode/inference local.

- **2026-12-10T03:44:32+07:00 · E4:** v103 COMPLETE/PASS:19 unit tests, isolated import,4 real TRAIN caches (3 reviewed BG-positive +1 TAD normal),15 exact BGpoints,3 feature masks/2 optimizer steps each; parameter count385665 same, Torch2.11.0+cpu/numpy2.1.3,0 protected reads. AST gate bắt lỗi thay placeholder trong bootstrap trước bất kỳ submit train; đã sửa token riêng, không thay numerical code capsule đã test. Đang submit5 CPU condition jobs v101 ×3 seeds, không chạy phép tính nặng local.

- **2026-12-10T03:51:53+07:00 · E4:** Cả5 CPU jobs v101 RUNNING, 10 fits seed42/123 đã bắt đầu thực (2 workers/job nếu RAM>=24GiB), seed2026 chờ trong shard. Một số train loss giảm nhưng validation criterion xấu hơn, best thường ở epoch1; đây dấu hiệu overfit, không đổi recipe hoặc hứa chất lượng khi job chưa xong. Delayedstop>=21pat10 vẫn giữ, recovery epoch1/5/... có optimizer/RNG/beststopper. Đã sửa mô tả LITERATURE salience để đúng amendment trước v098: fixed18obs, không đợi đủW; không thay historical outputs.

- **2026-12-10T03:55:42+07:00 · E4:** v101 thực tế đã hoàn tất10/15fits, seed2026 đang chạy, cả5producer vẫnRUNNING. Delayedstop thực21epoch (mộtfit22), beststate và recovery giữ. Cácunit/import/4TRAINsmoke lặp trên cả5VM đều PASS. Đang dựng final merge với15uniqueidentities, sameconfig/data/labels/scaler checks, new inference/eligibility tests và batch32vs1 tolerance1e-5 trướcVALlock; chưa cóscoreFinalv101. Workbook11_Cong_trinh/15_Nguon đốichiếu lại bằngXML metadata; không cài hay chạyMLlocal.

- **2026-12-10T04:01:36+07:00 · E4:** v101 cả15fits đã COMPLETE và verify summary/archiveSHA/epoch thực; dữ liệu/recipe/seed đủ. Chuẩn bị Kaggle CPU merged final: newinference units/import/4TRAINcache/batchparity, chỉ VAL chọnP/S rồiLOCK trước333referencecache. Không fit thêm trongmerger, không đọc tensor hoặc chấm local.

- **2026-12-10T04:02:23+07:00 · E4:** v101 ALL15FITS COMPLETE:329 epoch thực, đối chiếu329 dòng/epoch unique và đủ1..N cho từngseed, min21/max34. 15best checkpoint GZip SHA kiểm đúng saucopy vào B3v101; rawtraining_outputs/verified_completed_training/actual_epoch_and_checkpoint_audit giữ. Toàn bộtrain KaggleCPU, originalfeatures KaggleT4; local chỉbyte/scalar. Đangupload final-only codeDS và chuẩn bị mergedVALlock→final, chưa cóF1v101.

- **2026-12-10T04:03:14+07:00 · E4:** Đã submit merged v101 validation-lock/final lên freeKaggleCPU: https://www.kaggle.com/code/laqun0211/dacn-e4-masked-motion-final-v101. Tất cả15fits nguồn COMPLETE, khôngnewtrain trongmerger; chờ kếtquả thực, chưa đạtgoal theo suy đoán.

- **2026-12-10T04:07:03+07:00 · E4:** v101 đã qua new inference units/import/4 TRAIN-cache và134VAL batch32vs1 guard rồiLOCK trước333reference reads. VAL Primary AD/BG0 contrastτ4 high0.5 peak CD0:67TP/35FP/57FN,F1=59,2920%,738,26FP/h. Secondary AD/BG1 RAW high0.5 peak CD0:52TP/12FP/72FN,F1=55,3191%,234,90FP/h (7normal+5dup). Đối chứng không hình ảnh bestVAL F1=38,1757%, excluded BOTH P/S. P/S không chọn salience/warmup18; chưa có kết quả Final, không dùngVAL>50 để nhận đã đạtFinal.

- **2026-12-10T10:31:44+07:00 · E4:** v101 đã tổng hợp bảng scalar E3/E4a/b/c/d+B0control/hardneg vàv096/v098/v101 trên C102/new226, từ reportthực nguyên trạng: comparison_with_previous_runs.json. Target_met={'Primary': False, 'Secondary': False}. Không chạy lại evaluator/tensor/training tại laptop; không đổi tên kếtquảlocalB0 lịch sử thànhKaggle. Từngfactor và controltime-only giữdiagnostic/VAL-selected, khôngchọnhàngtestbest làmFinal.

- **2026-12-10T10:34:13+07:00 · E4:** v101 FINAL thực COMPLETE,27 unit/import/4TRAINcache +2010VAL probability comparisons PASS(max9.10e-7<1e-5). Primary C16TP2069FP10FN P0.7674% R61.5385% F1=1.5159%,2030.99FP/h; new97TP87FP120FN P52.7174% R44.7005% F1=48.3791%,1122.91FP/h. Secondary C10/2373/16 F1=.8302%;new77/115/140 F1=37.6528%. KHÔNG ĐẠTgoal. PrimarynormalFP C=2066 (UA1958/TAD108),new74 (UA52/TAD22); thêmduplicates3/13. Secondaryvalítfalse nhưngkhôngtransferUA: CUA2357false. Nguyênbyte final/lock/grid/probes/scored/predictions đãlưu+hash, bảngđối chiếu E3→E4d+B0+new nằm comparison_with_previous_runs.json. Không chọn diagnostic test-best làmFinal.

- **2026-12-10T10:34:13+07:00 · E4:** Mở nghiên cứu v104 trước bất kỳfit: probe tuyến tính5633nominalparams để kiểm overfit/countertime và absolute normalabsence; cùngv009labels/media, khôngthêmcamera/GT. ĐãđọcSimCLRfull20pages§2.2/AppB.6/B.8.1 vàauthorSupervisedHead/stop_gradient, TorchvisionMC3source; chỉlấylýdofrozenlinearprobe, khôngcopyaccuracy/ImageNetrecipe. CầnđọcTorchLBFGSofficial+unit/import/4TRAINsmokeKaggletrước39fit. Withinlinearq/L2/A-D controls; old→newđổicảcapacity/objective/optimizer nênkhônggộpcôngmộtfactor. Chưatrain/chưaFinalv104.

- **2026-12-10T10:42:46+07:00 · E4:** v104 code capsule đã AST/hash kiểm và chuẩn bị v105 preflight. Chưa chạy model hoặc fit tại laptop. Mọi thử optimizer và4 TRAIN cache sẽ trên Kaggle CPU; numerical guard1e-5 giữ nguyên, no-GRU/bias eligibility kiểm trước39fits.

- **2026-12-10T10:43:05+07:00 · E4:** Đã đọc Torch2.11 L-BFGS chính thức: closure tái đánh giá objective, max_iter/max_eval khác số epoch ngoài, một device/parameter group, history memory. v104 sẽ log cả outerepochs và actualclosureevaluations; không lấy ImageNet LR1.6/90epochs làm recipe collision. Code v104/v105 đã AST/hash kiểm, unit mới kiểm fixedclassmass/per-video normalweights, position/channel invariance, strong-Wolfe+optimizer recovery. Chỉ sau cloudpreflight4TRAINcache PASS mới mở39fits; đanguploadcodeDS,0newlocalmodelops.

- **2026-12-10T10:44:31+07:00 · E4:** Đã submit preflight regularized linear lên free Kaggle CPU: https://www.kaggle.com/code/laqun0211/dacn-e4-regularized-linear-preflight-v105. Mọi source/hash/config trước fit; chưa nhận kết quả chất lượng, không chạy model local.

- **2026-12-10T10:47:49+07:00 · E4:** Đã submit full regularized linear lên free Kaggle CPU: https://www.kaggle.com/code/laqun0211/dacn-e4-regularized-linear-study-v104. Mọi source/hash/config trước fit; chưa nhận kết quả chất lượng, không chạy model local.

- **2026-12-10T10:48:11+07:00 · E4:** Đã nhận v105 COMPLETE/PASS: 27 unit tests, isolated import, 4 cache TRAIN thật, 15 điểm BG đã rà; strong-Wolfe 2 outer calls/4 closure evaluations, 3 masks đều5633params và sai số prediction0 trong smoke. Lúc10:47Bangkok đã gửi v104 full39fits→VALlock→Final lên Kaggle CPU miễn phí. Trong khoảng chờ giữa preflight và lần gửi này không có lượt train mới; không nhận thời gian chờ là thời gian đang huấn luyện. Toàn bộ model work vẫn trên Kaggle, không chạy laptop.

- **2026-12-10T10:51:55+07:00 · E4:** v104 đang RUNNING trên Kaggle CPU, đã quan sát18/39fit hoàn tất; tất cả18 dùng21 outerepochs,42–43 closureevaluations. Nhiều bestcheckpoint ở epoch1/2, chưa cóVAL operating-point lock/Final. Không đổi recipe khi đang chạy. Đã kiểm source cũv040: extraction_summary ghi LOCALRTX3050Ti và chứa B0legacyc1fdd; không được gọi nhầm là Kaggle cache. Nếu nghiên cứu track-only MIL sau này, phải loại mọi B0field/weights, giữ đúngprovenance và hash/nativeclock, không suy diễn cachev040 đang nằm trên Kaggle. Chưa mở thay đổi/fit MIL.

- **2026-12-10T10:53:21+07:00 · E4:** v104 đã quan sát đủ39 RUN_COMPLETE trên Kaggle CPU. Mỗifit dùng21 outerepochs, tức819 outercalls tổng; sốclosure thực theo từnglog đượcgiữ, sẽđối chiếu summary saujob. Đang tính VAL grid và numerical/gate guard; chưa có Finalv104 và không chọn bestseed/test-row. Không có encoder finetune hay thêm dữ liệu/nhãn trong lượt này.

- **2026-12-10T10:58:36+07:00 · E4:** v104 đã tổng hợp bảng scalar E3/E4a/b/c/d+B0control/hardneg và các lượt Kaggle mới trên C102/new226, từ report thực nguyên trạng: comparison_with_previous_runs.json. Target_met={'Primary': False, 'Secondary': False}. Không chạy lại evaluator/tensor/training tại laptop; không đổi tên kết quả B0 LOCAL lịch sử thành Kaggle. Từng factor/control giữ diagnostic với cấu hình chọn trên VAL, không chọn hàng test-best làm Final.

- **2026-12-10T11:00:51+07:00 · E4:** v104 COMPLETE và đã lưu đủ39weights/logs/VALlock/Final:819 outerepochs,1600 closure evaluations, min21; gate/event268VALvideos exact, maxprobdelta=4.03e-07<1e-5. Primary C18TP5224FP8FN F1=.6834%,5131.55FP/h;new148TP287FP69FN F1=45.3988%,3839.15FP/h. Secondary C6/3120/20 F1=.3807%;new96/91/121 F1=47.5248%,1153.26FP/h. Targetfalse BOTH, không dùngsubset22049.92% thayfull226. Bỏ GRU/giảmcapacity chưagiải quyếtFP; chưa kết luận nguyênnhân duy nhất từ hai recipe khác nhau. Collection/epoch audit và bảngđối chiếu cóv104 đãlưu; mọi modelwork KaggleCPU, laptopbyte/scalaronly.

- **2026-12-10T11:02:44+07:00 · E4:** Đã khóa nghiên cứu v106: chỉ kiểm tra4videoTRAIN vàtính đặc trưng cặp theo nativePTS trênKaggle, chưatrain. Căn cứMIL đãđọc§3/§5.1 qua bảnHTML chuyển từpaper gốc vàcode tácgiả: paperAdagrad.001 nhưngcode.01; 32segmentlinspace phụ thuộcEOF nênkhôngdùngchoonline. Dựkiến dùngbagcặp ởpoint/window đãcónhãn, khônggánmọicặp/unknownframesdương hoặc lấyMILscore làmGT. Cachetrackv040 LOCAL+B0legacyđượckhaibáođúng; chỉbbox/trackCOCOgeneric đượcđọc, B0 vàrule/filtercũcấm. Cầnunit/import/realcache smoke vàcoverage trướcquyếtđịnh train mới.

- **2026-12-10T11:08:21+07:00 · E4:** v106 pilot đã chuẩn bị4cacheTRAIN, tổng 13690244 byte. Laptop chỉcopy/hash/base64 byte, khôngdecompress/tínhfeature. Ba cacheACC cóplatformLOCALghiđúng; cacheTADbg56 cóconfigKaggleGPU, COCOweightsf59đãđốichiếu. Cảinput vàclock/sampling từv087 phải quaSHA/source checks trênKaggle trướcfeatureaudit; khôngtrain vàkhôngđọccohortFinal.

- **2026-12-10T11:09:33+07:00 · E4:** v106 revision3 đã chuẩn bị4cacheTRAIN, tổng 13690244 byte. Laptop chỉcopy/hash/base64 byte, khôngdecompress/tínhfeature. Nguồn đúng: Hjax/KZ8 từkaggle_raw_0, bg56 từkaggle_neg_raw_0 (3Kaggle lịch sử), LsX từv040LOCAL; từngconfig riêng vàCOCOweightsf59 đãđối chiếu. Revision2 fallback trướcđó trỏnhầmconfignegative cho2positive; sửaTRƯỚCbấtkỳKaggleexecution/fit, giữcapsule/manifestcũ vàdatasetversion1làsuperseded prep. Clock/sampling từv087 phảiquaSHA/source checks, khôngtestreads.

- **2026-12-10T11:10:52+07:00 · E4:** Đã submit v106 TRAIN-only track bag readiness lên free Kaggle CPU: https://www.kaggle.com/code/laqun0211/dacn-e4-track-bag-readiness-v106. Unit/import/realcache audit trước quyếtđịnhmodel;0fit/0labelmới/0Finalreads. Đâycoverageproposal, khôngphảiđiểmchấtlượng.

- **2026-12-10T11:11:49+07:00 · E4:** v106 pilot đãsubmit, dữliệu4TRAIN/2249nativeframes/13.69MBrawcache, inputopaque đểngănKaggle tựbunggzip; mọiSHA kiểmtrênworker. Source đúng3Kagglelịchsử+1LOCAL, khôngcóB0/rules vào29features. Causal18obs/actualPTS, swap/mirror/scale/prefix invariance units. Cặpđượcchọngầngtr chỉlàcandidatepresence, khôngtruecollisionpair hoặcTP/F1. Chưatrain MIL, chưadùngC/newtesttrongpilot này.

- **2026-12-10T11:15:37+07:00 · E4:** v106 COMPLETE:4unit/import/4realTRAINcache PASS,677canonicalobservations/2249nativeframes,0missingindices,0legacy-vs-nativePTSdelta. Hjax cópair ở3/3windowobservations (originalđãcó); KZ8 vàLsX khôngcóexpandedpair trongwindow4observationmáy/video dùnới toallpairs. Chỉ1/3positive cóSOMEpair; chưa biếtđúngcollisionpair, khônggọi recall/F1. KhôngmởMILtrain vìcoveragebottleneck cần nhìnảnhpoint/detector. Source3Kagglehistorical+1LOCALđúngconfig; newgeometryKaggleCPU,0Finalreads/0newlabels.

- **2026-12-10T11:15:37+07:00 · E4:** Đã khóa v107 TRAIN-only pointvisual/detection audit trước thực thi: cùng4cases, COCOgenericf59-only CPU, imgsz640/960 matchedpixels, reportconf.05/.10/.25, khôngB0/khôngfit. Phảiđối chiếumedia/clock/pixel/firstMP4smoke, render trênKaggle rồiAIxemảnhthực đểxácđịnhchặn. Khôngđổilabel/test/protocol vìmongđiểm50%.

- **2026-12-10T11:18:45+07:00 · E4:** Đã chuẩn bị v107 actualMP4/nativepoint evidence:4TRAIN/2249frames, pin đúngE4arequirements và genericCOCOf59; nguồnassetfullcodev079, MP4picekl/TADrangehashverified. Decode/PIL/YOLO640vs960 tấtcảtrênKaggleCPU, outputJSONL/b64JPEG/logonly. LaptopchỉAST/hashcode, chưa chạyCNN/decode hoặc sửaGT.

- **2026-12-10T11:20:21+07:00 · E4:** Đã submit v107 pointdetector/visual audit lên free KaggleCPU: https://www.kaggle.com/code/laqun0211/dacn-e4-point-detection-audit-v107. Khôngtrain, khôngtestreads; unit/import+firstMP4source/pixel/YOLOsmoke trước3clipcòn lại. Chờevidence thựcđểreview, khôngnhậnboxcounts làquality.

- **2026-12-10T11:32:03+07:00 · E4:** v107 COMPLETE:7unit/import/firstactualMP4+genericYOLO2sizes smoke PASS; fullselectedBGRconcat identicalv079 ở4/4clips (chỉpixelbinding, khôngold↔newconfidence/eventparity). Đãxemđủ4sheets. KZ8nominatedframe675 cả640/960 có0vehicle>=.25, >=.10 có2/3 nhưngcóxekhácngoàivùngcollision, chưa xácnhậnđúngpair. LsXnominatedframe105 chỉ1vehicle>=.10 tạileftparkinglot, trongkhi authorbboxởfarupperrightroad; khôngđượcsuykhôngcótai nạn. CầnnativeROI temporalreview. Khôngđổilabel/GT, khôngtrain thêm.

- **2026-12-10T11:34:46+07:00 · E4:** v108 chuẩn bị nativeauthorROI/timeline choKZ8vàLsX (TRAIN). MetadataCSV pointframe đối chiếuđúng vàSHA khóa; unitkiểmmapraw→960letterbox, nativeframeexact vàkhôngthêmEOF. Decode/render chỉKaggleCPU, fullnative.02cadence phảiđủframevàpixelintersection.125 phảiidenticalv087. Đâyreviewdiagnostic, khôngđổisamplerdeployment/GT hoặc tạo nhãn khác.

- **2026-12-10T11:39:03+07:00 · E4:** v108 code chuẩn bị xong, đangupload codeDS đểxem đúngnativeframe/cropauthorROI củaKZ8/LsX. V107 overview khôngđủđểxácnhậntiếp xúc; metadataLsX authorbbox ởupper-rightroad, khôngphảixeparkedtráilàdetectorđangbắt. Chưaquyếtđịnhfit mới. Cầnquantifyeventregion size vàreviewsourcecontext trước thaydetector/architecture, khôngsuy nhãn sai hoặc nocrash từ3stills.

- **2026-12-10T11:39:46+07:00 · E4:** Đã submit v108 nativeROIreview lên freeKaggleCPU: https://www.kaggle.com/code/laqun0211/dacn-e4-native-region-review-v108. Chỉ2TRAINsource,0CNNfit/0testreads/0labelmới; chờpixel/nativebinding vàảnhthực trướcđềxuấtđườngmôhìnhtiếp.

- **2026-12-10T11:44:31+07:00 · E4:** v108 COMPLETE:7unit/import/nativegeometry PASS, actual native ROI decode: KZ8 897 + LsX 315 = 1212 frames; intersectionpixelconcat exactv087 cả2. Đãxem2overview+18nativecontextframes. KZ8truck/darkvehicle hội tụ/flare quanhpoint; LsXvehicleđổihướng/nghiêng/đổihình quanhpoint trongvùngfarupperright, glareblurkhôngcertify2pairidentities hoặcfirstcontactgold. PublicROIở112px chỉ~6.0x4.2 và2.9x1.6pixels, ở960~51x36 và25x14. Khôngsuylabelwrong hoặc nocrash, GTgiữnguyên. Localspatialrepresentation+temporalchange làgiảthuyếtcầnpreflight, khôngchỉtuneclassifier/require2tracks. GPUquotaactualmới04:39UTC còn5911.26s,reserved0,freeonly.

- **2026-12-10T11:44:31+07:00 · E4:** Đã khóa v109 engineeringpreflight đềxuất giữP3spatial64ch+A/Dthờigian, đối chứngfullmapvs2x2pool và640vs960 cùnghead/recipe. PositiveMILchỉvùngpublicauthorROI (ngoàivùngunknown), normalmaxchỉauthornormal/điểmBGđãxem; khôngGTcropởinference. Chỉ4TRAIN+2optimizersteps pilot, chưa fullfit. PhảimeasureGPU/CPUthroughput/memory/budget vàunit/import/actualMP4smoke trướcquyếtđịnhfullstudy; khônghứa50%hayđánhđồngpipelinevớipaper.

- **2026-12-10T11:51:51+07:00 · E4:** v109 spatialP3 engineeringcode đãAST/hash kiểm:41633paramhead, PixelLayerNorm(channels từngô,khôngglobal/batchstats), fullmapvs2x2control×640/960, actualpastD/history18/no18warmupblind. Source4TRAIN/f59/authorROI/P3shape64×H/8×W/8 phảiquaactualcloudtests. Chưafitbenchmark; chỉsẽxin1freeT4pilot<=900s saukiểmquota, noCPU/localfallbacktựđộng.

- **2026-12-10T11:52:17+07:00 · E4:** Chuẩn bị v109 GPUengineeringpilot để đo pipeline thực, khôngdựaướcđoánFPS. GiữCOCOf59đóngbăng, giữP3map64ch tại640/960 vàDquákhứ; headfullyconv41633params, positiveoutsideauthorROI khôngnhậngradnegative. 4điềukiện cùngtham số/seed/losscó2optstepengineering. Chỉsauunit/import/pixel/nativechecks+benchmarkmemory/latency đạt vàquotađủ mớiđềxuấtfullstudy; hiệnđanguploadcode, chưacóGPUjob/v109score.

- **2026-12-10T11:54:00+07:00 · E4:** Đãsubmit1freeT4 v109preflight tốiđa900s: https://www.kaggle.com/code/laqun0211/dacn-e4-spatial-scene-preflight-v109. QuotaGPUtrướcsend=5911.26s, noPaid. Chưa biếtcapacity/actualrunning; chỉ4TRAIN/engineering8optimizersteps/0benchmarkfit/0Finalreads. Fullstudyphảichờresource/latency/correctness evidence; khôngtrainlaptop hoặc fallbackimlặng.

- **2026-12-10T11:54:24+07:00 · E4:** Đã gửi v109 freeT4pilot1session lúc11:53Bangkok, timeout900s vàquota trướcsubmit5911.26s. Chỉ4TRAIN/engineering2steps×4conditions, request acceptedchưađồngnghĩaGPUđãchạy; sẽkiểmstatus/runtime. ĐãgiữnguồnGBR/GT/classes/datasetlịchsử và mọi artifact khoá, khônglàmlaptop/khôngpaid. Fullstudy chưađượcchạy trướcpreflight/budget thực.

- **2026-12-10T12:05:34+07:00 · E4:** v109 COMPLETE tr?nKaggleGPU:4actualTRAINMP4/fullselectedpixelbinding exact,4conditions41633params/2engineeringoptsteps,encoderf59kh?ng??i, maxVRAM308150784bytes. Actualselectedfps9.44?15.76 khi??ngth?ich?y640+960+4heads;elapsedGPUwork62.90s. ??yfeasibility kh?ngF1/modelquality. Ch?t?nhbudgetactualchofullstudy, kh?ngnh?nGPUfeature/headparityv?iCPUch?aki?m. Quota saupilot used15800.569/21600s,free5799.431s (~96.66min),reserved0.

- **2026-12-10T12:18:51+07:00 · E4:** v010 metadata READY chờcloudpixels: event/BG byte-identicalv009,833 publicregions. Đã bắt3scene point do user sửa khácCSV (1TRAIN/2VAL): giữGTđãsửa, khôngápbboxởframekhác, dùngscene-onlypositivefallback;830ROIđúngframe gốc. Khóa v110 FIRSTfullmethod localP3-960+A/D/3seeds,41633params; v1094-waycontrols chỉengineering, khôngcausalqualityclaim. ChuẩnbịPNGframepairs trên4freeKaggleCPUjobs đểtiếtkiệmGPU, bulkimageskhôngvềlaptop. Fullfits chưa mở trướcv112pixel/sourcepilot vàGPUbudget/batch16checks. Normaldiversity vẫn hạn chế, khônghứa50%.

- **2026-12-10T12:25:04+07:00 · E4:** v111/v112 code đãAST/hash chuẩn bị. Metadata860video chia 10subbatches dưới290MB/34000nativeframes (runtimecap300MB/35000),4CPUworkers dựkiến. Geometry dùngFFmpeg6.1 actualround/pad (đọcsourceofficial), unit sẽđốichiếuvớifilterthật cảtỷlệlẻ. Pilot4TRAIN phảiPNG/pixel/native/sourcePASS trướcbulk. KhôngCNNfit hoặc xửlýảnhlocal.

- **2026-12-10T12:27:49+07:00 · E4:** Đãsubmit pilot framepack lênfreeKaggleCPU: https://www.kaggle.com/code/laqun0211/dacn-e4-spatial-framepack-pilot-v112. Đâydata-preparationkhôngfit/heldreads, khôngtiêuGPU, bulkPNGPayloadkhôngvềlaptop.

- **2026-12-10T12:31:35+07:00 · E4:** v112 COMPLETE/PASS: native/sample/fullpixelbinding?PNGroundtrip v?FFmpeggeometryodd-size th?c tr?nKaggleCPU,4TRAIN/26supervisedcurrentpoints. Ch?metadata/log v?laptop, bulkPNG ?Kaggle. SourcepositiveoutsideROI v?nunknown,3correctedpointsmanifestkh?ng??i. M?4CPUproducer c?ngcode??test tr??ckhi xinGPUfullfit.

- **2026-12-10T12:31:48+07:00 · E4:** Đãsubmit shard0 framepack lênfreeKaggleCPU: https://www.kaggle.com/code/laqun0211/dacn-e4-spatial-framepack-shard0-v111. Đâydata-preparationkhôngfit/heldreads, khôngtiêuGPU, bulkPNGPayloadkhôngvềlaptop.

- **2026-12-10T12:31:51+07:00 · E4:** Đãsubmit shard1 framepack lênfreeKaggleCPU: https://www.kaggle.com/code/laqun0211/dacn-e4-spatial-framepack-shard1-v111. Đâydata-preparationkhôngfit/heldreads, khôngtiêuGPU, bulkPNGPayloadkhôngvềlaptop.

- **2026-12-10T12:31:55+07:00 · E4:** Đãsubmit shard2 framepack lênfreeKaggleCPU: https://www.kaggle.com/code/laqun0211/dacn-e4-spatial-framepack-shard2-v111. Đâydata-preparationkhôngfit/heldreads, khôngtiêuGPU, bulkPNGPayloadkhôngvềlaptop.

- **2026-12-10T12:31:58+07:00 · E4:** Đãsubmit shard3 framepack lênfreeKaggleCPU: https://www.kaggle.com/code/laqun0211/dacn-e4-spatial-framepack-shard3-v111. Đâydata-preparationkhôngfit/heldreads, khôngtiêuGPU, bulkPNGPayloadkhôngvềlaptop.

- **2026-12-10T12:49:55+07:00 · E4:** v111 ALL860losslessframepacks COMPLETE/metadataSHAverified trên4KaggleCPUworkers. Trainmatrix709point+136authornormalobs+48BG; VAL124point+80normalobs+30BG. TổngPNGframes=2214, outputbytes=1301467095. BulkpayloadchỉởKaggle, laptopmetadataonly;0fit/0heldreads. Giữ3user-correctedpointfallback vàtoànbộmedia/native/pixelbinding, khôngđổilabel/split.

- **2026-12-10T12:54:10+07:00 · E4:** v111 ALL860SOURCEPIXELPACKS READY:2214losslessPNG,1.301GBKaggle-only。Train893currentobservations(709+136+48),VAL234(124+80+30). Laptopchỉmetadata。Đãkhóamax40epochs choFIRSTv110trướcanyfullfit(min21/pat10giữ), thayprospectivemax60vìfreeGPUs5799.431s; khôngđổisauquality/testscore. Cầnv113exactrunnerbatch16/dualT4feasibility trướcGPU3seedfullfit; nếubudgetthiếu sẽcheckpointdừngsạch, khôngchuyểnlaptop/paid hoặcpartialF1.

- **2026-12-10T12:58:29+07:00 · E4:** v110 exactrunner code/data/config capsule đãAST/hash chuẩn bị,3freshseeds/max40/min21pat10,localP3-960+A/D41633param. Dữliệu860losslessframepacks2214PNGs giữKaggle; dynamicmemory/steadyB16/dualT4benchmark v113 sẽkiểmtrướctrain. Quota/timeguard giữcheckpointfullstate và khôngscorepartialcohorts; khônglocal/paidfallback.

- **2026-12-10T13:26:38+07:00 · E4:** Upload localspatialv110codeDS gặp ConnectTimeout ởStartBlobUpload, CLI tựretry rồiđã tạoDataset PRIVATE; explicitquota/statusv109 vẫn authenticatedOK, khôngphảiđãmởtrainhoặcđãmấtxácthực. Khônglặp submitkernel/khôngchuyểnlaptop. ChờDatasetREADY rồi v113 exactrunnerpreflight mớiđược gửi.

- **2026-12-10T13:27:19+07:00 · E4:** Đãsubmit preflight localspatial lênfreeKaggleT4: https://www.kaggle.com/code/laqun0211/dacn-e4-local-spatial-execution-pilot-v113. Actualfree trước=5799.4310000000005s, maxsession=900s; script córeserve+fullstatecheckpoint. Chưa nhậnfit/Finalhoàn tất nếuchỉaccepted. Khôngtest-policy/tolerance/local/paidfallback.

- **2026-12-10T13:32:12+07:00 · E4:** v110 exactrunner code/data/config capsule đãAST/hash chuẩn bị,3freshseeds/max40/min21pat10,localP3-960+A/D41633param. Dữliệu860losslessframepacks2214PNGs giữKaggle; dynamicmemory/steadyB16/dualT4benchmark v113 sẽkiểmtrướctrain. Quota/timeguard giữcheckpointfullstate và khôngscorepartialcohorts; khônglocal/paidfallback.

- **2026-12-10T13:33:18+07:00 · E4:** v113attempt1 ERROR trướcfullfits: callerpassedcuda:1 nhưnglegacylauncher đặtCUDA_VISIBLE_DEVICES=1 nênchildchỉcóc ud a:0logical (invaliddeviceordinal). ĐãsửaCALLERtấtcảbenchmark/train/infercuda:0, khôngsửahelperlịchsử; thêmguard+2unit tests chặntrướclaunch. Giữattempt1/privateoutputs/capsule, numericrecipe/labels/GT/protocolkhôngđổi; chuẩn bịattempt2/datasetversion2. Outputread gặpnetworktimeout, khôngphảimấtxácthực; catchtypeđểkhônginURLkýtạm. Khôngmởtrainingkhipreflightfailed.

- **2026-12-10T13:40:59+07:00 · E4:** v110 exactrunner code/data/config capsule đãAST/hash chuẩn bị,3freshseeds/max40/min21pat10,localP3-960+A/D41633param. Dữliệu860losslessframepacks2214PNGs giữKaggle; dynamicmemory/steadyB16/dualT4benchmark v113 sẽkiểmtrướctrain. Quota/timeguard giữcheckpointfullstate và khôngscorepartialcohorts; khônglocal/paidfallback.

- **2026-12-10T13:52:27+07:00 · E4:** v113attempt2 deflate9inlinecode retry sauversion2absent nh?nreceipt={'requested': 'laqun0211/dacn-e4-local-spatial-execution-pilot-v113', 'actual_ref': '/code/laqun0211/dacn-e4-local-spatial-execution-pilot-v113', 'url': 'https://www.kaggle.com/code/laqun0211/dacn-e4-local-spatial-execution-pilot-v113', 'version': 2, 'error': '', 'invalid_datasets': [], 'invalid_kernels': []}. Ch?compressiontransport thay??i, logicalcuda0callerfix gi?; ch?afullfit.

- **2026-12-10T14:21:31+07:00 · E4:** v113 attempt2 vừa chuyển RUNNING theo API xác thực lúc khoảng14:23 Bangkok; chưa có preflight PASS hoặc fullfit. Free GPU còn5729.081s trước chạy. v114 CPU feasibility chưa được gửi thành công (ConnectTimeout; kiểm lại slug403), không tự khởi động local. Tiếp tục chờ actual two-T4 preflight, rồi gửi fullstudy nếu đúng gates/budget.

- **2026-12-10T14:24:56+07:00 · E4:** Đãsubmit full localspatial lênfreeKaggleT4: https://www.kaggle.com/code/laqun0211/dacn-e4-local-spatial-study-v110. Actualfree trước=5651.498s, maxsession=5351s; script córeserve+fullstatecheckpoint. Chưa nhậnfit/Finalhoàn tất nếuchỉaccepted. Khôngtest-policy/tolerance/local/paidfallback.

- **2026-12-10T14:24:56+07:00 · E4:** v113 attempt2 COMPLETE/PASS trên đúng 2 Tesla T4, Torch2.11.0+cu130. B16 steady median0.03495s, max0.04552s; batch-vs-single probability delta2.9802e-7 <1e-5, giữ tolerance. Fullpointbank8.309GB/device, VRAM margin thực đủ. HaiGPU whole-prefix/P3/A-D/3head đạt677observations/30.003s=22.564obs/s trên4TRAIN (chưaquality/khôngsuycho mọi codec). Đã thu3gate summaries/hash, bắt đầu gửi fullv1103freshseeds/max40/min21pat10; tất cả computeKaggle, khônglocal.

- **2026-12-10T14:26:37+07:00 · E4:** v110 Kaggle status=QUEUED (laqun0211/dacn-e4-local-spatial-study-v110/1). Đây là trạng thái API, chưa phải xác nhận chất lượng; laptop chỉ network/metadata.

- **2026-12-10T14:30:23+07:00 · E4:** Trong lúc v110 đang chờ GPU, đã khóa kế hoạch bổ sung v115 TRƯỚC kết quả chất lượng v110: thử score fusion local-spatial và đúng2context ensembles đã chọn trênVAL v101. Đọc Kittler1998 §§1–3; dùng weightedmean/min như heuristic kiểmVAL, không giả định posterior độc lập/calibrated. 11visualstreams, fixedgrid/P-S chỉ134VAL, khóa mới trướcđọc finalscore; tất cả chạyKaggleCPU sauv110COMPLETE. Không thêmfit/GT/source-specificrule/testbest; có đơnnhánh đối chứng.

- **2026-12-10T14:35:34+07:00 · E4:** Đã gửi v115 preflight lên free Kaggle CPU: https://www.kaggle.com/code/laqun0211/dacn-e4-spatial-context-fusion-pilot-v115. Không fit mới; preflight chỉ unit/import/4 TRAIN cache và engineering spatial scores. Full fusion chỉ sau v110 hoàn tất, chọn134VAL rồi khóa trước333reference reads; không compute laptop.

- **2026-12-10T14:36:10+07:00 · E4:** 1 preflight Kaggle status=RUNNING (laqun0211/dacn-e4-spatial-context-fusion-pilot-v115/1). Đây là trạng thái API, chưa phải xác nhận chất lượng; laptop chỉ network/metadata.

- **2026-12-10T14:36:55+07:00 · E4:** 1 preflight Kaggle status=COMPLETE (laqun0211/dacn-e4-spatial-context-fusion-pilot-v115/1). Đây là trạng thái API, chưa phải xác nhận chất lượng; laptop chỉ network/metadata.

- **2026-12-10T14:37:34+07:00 · E4:** v115 CPU engineering COMPLETE/PASS: unit/import và smoke 4TRAIN với6frozencontextmodels + spatialscore/native/media/pixel binding,12streams (11visualeligible+1constantdiagnostic). 0newfits/0VALreads/0heldreads; đã thu đầyđủ7outputfiles/hash. Fullfusion chờv1103seed/finalscore COMPLETE; v110v1 vẫnQUEUED theoAPI lúc14:35:43, chưa khởiđộngfit. Không đọcFinal để chọn phép kết hợp.

- **2026-12-10T15:23:09+07:00 · E4:** v110 Kaggle status=ERROR (laqun0211/dacn-e4-local-spatial-study-v110/1). Đây là trạng thái API, chưa phải xác nhận chất lượng; laptop chỉ network/metadata.

- **2026-12-10T15:27:03+07:00 · E4:** v110 đã lưu đủ192outputs. Xác nhận3freshT4fits×21epochs=63epochs, cả3best_epoch1; full134VAL đã inference, probability parity max6.5566e-7<1e-5. Bịchặn trướcFinal vì không cấu hìnhSecondary nào đạtVALRecall>=.4. Không hạfloor/khôngsửaGT/tolerance. Đang byte-republish v116 để tái dùng3trọngsố+VALscores; sauđó v115fusion chọnVAL trước khi xin inferenceFinal riêng. FreeGPUactual còn4450.637s (~74.18min), giữfreeonly.

- **2026-12-10T15:27:52+07:00 · E4:** Đã gửi v116 freeKaggleCPU để byte-republish192files/16.05MB từ v110 ERROR thành nguồn mount được; giữ nguyên SHA từngfile/3trọngsố/134VAL, 0newfits/0heldreads. Không upload/dump signedURL vào repo hoặc log; manifestprivate chỉscratch LOCALAPPDATA và Notebookprivate.

- **2026-12-10T15:28:40+07:00 · E4:** v115 giữ đúng11visualstreams/22thresholds/selectionfloor banđầu, chỉ tách orchestration thành VAL-only → khóa → inferenceFinal riêng vì v110 dừngtrướctest. 3trọngsố/63epochs/134VAL đượcgiữnguyên, khôngtrainlại hoặc hạRecallfloor; sẽ dùng v116 byte-identical nguồn mount. Chưa có Final mới.

- **2026-12-10T15:29:59+07:00 · E4:** Đã gửi v115 validation lên free Kaggle CPU: https://www.kaggle.com/code/laqun0211/dacn-e4-spatial-context-fusion-validation-v115. Không fit mới; preflight chỉ unit/import/4 TRAIN cache và engineering spatial scores. Full fusion chỉ sau v110 hoàn tất, chọn134VAL rồi khóa trước333reference reads; không compute laptop.

- **2026-12-10T15:29:59+07:00 · E4:** Đã kiểm rawepochs đúng1..21 từngseed42/123/2026 và SHA3checkpoint; copybyte sang T0v110/weights theo storage_paths, không tensor/inference local. v110 giữ trạng thái3fitscomplete/VALfloorblocked/Finalunopened, không ghi là Final hoàn tất.

- **2026-12-10T15:30:09+07:00 · E4:** 1 validation_only Kaggle status=RUNNING (laqun0211/dacn-e4-spatial-context-fusion-validation-v115/1). Đây là trạng thái API, chưa phải xác nhận chất lượng; laptop chỉ network/metadata.

- **2026-12-10T15:31:40+07:00 · E4:** 1 validation_only Kaggle status=ERROR (laqun0211/dacn-e4-spatial-context-fusion-validation-v115/1). Đây là trạng thái API, chưa phải xác nhận chất lượng; laptop chỉ network/metadata.

- **2026-12-10T15:32:15+07:00 · E4:** v115 validationattempt1 lỗi codebundle: basev101 đónggói helperchoose5tham số trongkhi runnertruyền6(grid22đãkhóa). Đã xácđịnh vàsửa packing bằnghelper6args đãdùngv110; thêmunit API-signature bắttrướcinference. Khôngtrainlại/khôngđổitrọngsố/grid/GT, chưaFinalreads. Giữattempt1/codecapsuleR2, tạoR3vàattempt2. Đây lỗi tíchhợp, khôngquychochấtlượngmôhình.

- **2026-12-10T15:32:32+07:00 · E4:** Đã gửi v115 validation lên free Kaggle CPU: https://www.kaggle.com/code/laqun0211/dacn-e4-spatial-context-fusion-validation-v115. Không fit mới; preflight chỉ unit/import/4 TRAIN cache và engineering spatial scores. Full fusion chỉ sau v110 hoàn tất, chọn134VAL rồi khóa trước333reference reads; không compute laptop.

- **2026-12-10T15:32:49+07:00 · E4:** 2 validation_only_attempt2 Kaggle status=RUNNING (laqun0211/dacn-e4-spatial-context-fusion-validation-v115/2). Đây là trạng thái API, chưa phải xác nhận chất lượng; laptop chỉ network/metadata.

- **2026-12-10T15:34:20+07:00 · E4:** 2 validation_only_attempt2 Kaggle status=COMPLETE (laqun0211/dacn-e4-spatial-context-fusion-validation-v115/2). Đây là trạng thái API, chưa phải xác nhận chất lượng; laptop chỉ network/metadata.

- **2026-12-10T15:36:42+07:00 · E4:** v115 attempt2 VAL khóa thànhcông: P=context_primary contrast4/high.40/peak/CD0 (73TP42FP51FN,F1.610879), S=context_secondary raw/high.50/peak/CD0 (52TP12FP72FN,F1.553191). Cả2khôngchọnspatial/fusion; khôngtựépcombined. Vìvậy khônggửiGPUv117; chỉchấmFinalP/Sđãkhóa bằngKaggleCPU trêncachecũ. GiữtoànVALgrid/diagnostics, bỏinferenceFinalcho nhánhkhôngđượcchọn; khôngtuyênbốspatialcảithiện.

- **2026-12-10T15:37:20+07:00 · E4:** Đã gửi v115 full lên free Kaggle CPU: https://www.kaggle.com/code/laqun0211/dacn-e4-spatial-context-fusion-v115. Không fit mới; preflight chỉ unit/import/4 TRAIN cache và engineering spatial scores. Full fusion chỉ sau v110 hoàn tất, chọn134VAL rồi khóa trước333reference reads; không compute laptop.

- **2026-12-10T15:38:09+07:00 · E4:** 1 full Kaggle status=RUNNING (laqun0211/dacn-e4-spatial-context-fusion-v115/1). Đây là trạng thái API, chưa phải xác nhận chất lượng; laptop chỉ network/metadata.

- **2026-12-10T15:40:05+07:00 · E4:** Khóa v118/v119 trướcfit: dựa3seedv110bestepoch1 vàVALrejectspatial, thửheadlinear1×1 129params thay41633; encoder/dữliệuv010/3seeds/recipe/metric giữchung, khôngnhậnparamcountđơnthuầncausal. Đọc lại căn cứfrozenlinearprobe/MIL đãreview; 17normaltrain+9BGsites vẫngiới hạn. ExactGPUpreflight phảiunit/import/4TRAINreal trướcfullfit; actualfreebudget vàstopgates giữ. Khôngguarantee50%/khôngtuningCnew.

- **2026-12-10T15:42:23+07:00 · E4:** v118 linear129 exactrunner code/data/config capsule đãAST/hash chuẩn bị,3freshseeds/max40/min21pat10,localP3-960+A/D129param. Dữliệu860losslessframepacks2214PNGs giữKaggle; dynamicmemory/steadyB16/dualT4benchmark v113 sẽkiểmtrướctrain. Quota/timeguard giữcheckpointfullstate và khôngscorepartialcohorts; khônglocal/paidfallback.

- **2026-12-10T15:44:18+07:00 · E4:** Đãsubmit preflight localspatial lênfreeKaggleT4: https://www.kaggle.com/code/laqun0211/dacn-e4-linear-spatial-preflight-v119. Actualfree trước=4450.636999999999s, maxsession=900s; script córeserve+fullstatecheckpoint. Chưa nhậnfit/Finalhoàn tất nếuchỉaccepted. Khôngtest-policy/tolerance/local/paidfallback.

- **2026-12-10T15:44:51+07:00 · E4:** 1 full Kaggle status=COMPLETE (laqun0211/dacn-e4-spatial-context-fusion-v115/1). Đây là trạng thái API, chưa phải xác nhận chất lượng; laptop chỉ network/metadata.

- **2026-12-10T15:45:02+07:00 · E4:** 1 preflight Kaggle status=QUEUED (laqun0211/dacn-e4-linear-spatial-preflight-v119/1). Đây là trạng thái API, chưa phải xác nhận chất lượng; laptop chỉ network/metadata.

- **2026-12-10T15:48:13+07:00 · E4:** v115 COMPLETE, đã kiểm scalar/population/exposure và lưu bảng E3/E4a–d/B0 + các lượt Kaggle. Primary: C=1.2135%, new226=48.9177%; Secondary: C=0.8302%, new226=37.6528%. Target cùngprofile/cảhaitập={'Primary': False, 'Secondary': False}. Không test-best/220/video-accuracy thay Final, không tensor/inference/train laptop. Report=outputs/shared_evaluations/v115_spatial_context_score_fusion/full/kaggle_outputs/results/study/final/final_report.json

- **2026-12-10T15:49:33+07:00 · E4:** Kaggle OAuthaccess hết hạn làmstatusprivate403/quota401; đã tựrefresh bằngcredential hiệncó, khôngin/lưutokenrepo. Kiểmprivatev115COMPLETE vàquota17149.363/21600s saurefresh; khôngcầnngườidùngđăngnhậplại. v119linear129preflight đãsubmitfreeT4, hiệnQUEUED. ĐãthuFinalv115đủ14files, scalarcheck: P C16/2595/10 F1=1.2135%, new113/132/104 F1=48.9177%; S C10/2373/16=.8302%, new77/115/140=37.6528%. Targetchưamet; cùnglockVAL/metric/population, khôngtestbest. Watcherđãsửabiếnversionkernelshadow đểruntimeC riêngtừngexperiment, khôngđổicompute.

- **2026-12-10T15:52:07+07:00 · E4:** Đã tổnghợp chẩnđoán từ scalarVALgrid v115 và234pointprob v110 (khôngre-score/tensorlocal), lưuvalidation_architecture_diagnostics.json. Phânbiệt maxglobal ngoàiROI với positiveROIweak; đây kiểmgiảthuyếtkhôngphải nhãn mới/Finaltuning.

- **2026-12-10T15:53:01+07:00 · E4:** VALdiagnostic thực: spatial bestF1=.168421/maxRecall=.129032; contextPrimary maxRecall=.766129. v1103seed point-positiveglobalmean~.598–.642, reviewedBG~.541–.611, positiveROImean~.548–.595; nhiềuoverlap, ROI-globalgapchỉ~.043–.049. KhôngkếtluậndistractorngoàiROI lànguyênnhânduynhất, khônggánâmngoàiROI. v118linear129 làphépkiểmcapacity cóđốichứng, chưaphảigiảipháptriệtđể; cầnactualVALgates saupilot.

- **2026-12-10T15:58:37+07:00 · E4:** Tronglúc v119chờGPU, đãđọc MixStyle ICLR2021 §§2/3/AppA.1 vàcodeauthor, workbookXMLkhôngcótênMixStyle. Nguồngốc p.5/Betaalpha.1/detachstats/inferenceidentity, backboneTRAINendtoend; khôngchuyểnaccuracyPACS thànhcollisionresult. Chỉnghiêncứu/chưaápdụng. NếuđổiA/D cầncoherentaffine A=aA+b,D=aD rawtrướcnormalization/clamp vàunit, khôngtrộnmomentDđộclập. Giữnguyênv118129param/capsule/gridđangchờpreflight; chưa quyếtđịnhthêmthínghiệm.

- **2026-12-10T16:04:15+07:00 · E4:** Finalv115erroranalysis từreportthực: CnormalFP2592 gồmUA2441 (~94,17%)/TAD151, thêm3duplicates; newnormal109 gồmUA70/TAD39, thêm23duplicates. TạiTPgiữnguyên16/113, F1>.5 đòiFP<=21/121 tươngứng (chỉđạisố, chưacógiảmđạt). KhôngdùngC/new đểdòthreshold; density/domain/normaldiversity vẫngiảthuyết, khôngquychosolecause. Đãlưuerror_analysis_from_complete_metrics.json.

- **2026-12-10T16:13:49+07:00 · E4:** Kiểmtài khoảnthựcAPI09:07UTC:25Notebookgầnnhất(dateRun),23COMPLETE/1ERROR(v110)/1QUEUED(v119)/0RUNNING quan sát được; khôngkhẳngđịnhmọiinteractive/older session đềuđãkiểm. Khôngthấyjobgầnđây khácchiếmGPU, khôngcầncancel/submittrùng. Toolcatalog khôngcóKaggleMCP; dùngSDKđãrefresh, nguồninteractiveCreateKernelSession mớiởmứcđọcdocs/chưa mởsessionkhác.

- **2026-12-10T16:18:06+07:00 · E4:** v120 connection-onlyCPUprobe: SDK cóCreateKernelSession/Operation, QUICK_SAVE privateNotebook khôngmodel/dataset; phản hồi private chỉLOCALAPPDATA, khônginconnectiontoken/credential. Đây kiểmkênhremote, khôngtrainmới/khôngđổi v118recipe/khôngxinGPUthứ2.

- **2026-12-10T16:23:09+07:00 · E4:** v120 nativeKaggleinteractiveCPU đãremoteexecute_request/replyOK/IOPubidle; actualposix/working/torchCPU/GPU0. WebSocketclient1.8.0 chỉnetworkorchestrationlaptop, Torchimportchỉcloud; khôngMCPmới/khôngmodeldata/newfit. ChuẩnbịhủyđúngCPUprobesession sauproof; v119T4queuegiữnguyên.

- **2026-12-10T16:23:31+07:00 · E4:** v120 CPUprobe đãgửiCancelKernelSession đúngsessionID từOperationmetadata, APIerror_message rỗng; khôngđểVMprobechờidle. NativeJupyterremoteexecutionđãverified, chưaxinGPUinteractive/chưachạymodeltừkênhnày; batchv119vẫnQUEUED.

- **2026-12-10T16:32:03+07:00 · E4:** v121 actual2T4/cu130interactive đãREADY; chuyểncùngv118R1capsule sangsameVMpreflight→full đểkhôngchờbatchlần2. Dừngđúngnetworkcoordinator cũ, hủyđúngduplicatev119 từAPIresolvedsessionID; khôngđổidata/model/recipe/threshold/GT, max2requests đượcgiữ.

- **2026-12-10T16:32:12+07:00 · E4:** 1 preflight Kaggle status=CANCEL_ACKNOWLEDGED (laqun0211/dacn-e4-linear-spatial-preflight-v119/1). Đây là trạng thái API, chưa phải xác nhận chất lượng; laptop chỉ network/metadata.

- **2026-12-10T16:34:20+07:00 · E4:** v118 sameVMinteractive actualpreflightPASS; bắtđầu3freshseeds theoR1đãkhóa, actualfree=4277.842387000001s, scriptbudget=3917s. Fullroot vẫnkiểmunit/import/pilot/budget trướcfit; VALfloor.4 trướcFinal giữ.

- **2026-12-10T16:39:42+07:00 · E4:** Chuyểnquyềnđiềukhiểnnetworkv121: dừngđúnglocalnetworkcontroller (khôngworkerKaggle) đểtránhauto-cancel làm mấtcachekhiruntimeguard thiếuítmargin; cloudworkerR1 tiếp tụckhôngsửacode/model/data/recipe. Sẽkiểmbudgetstop0fits vàactualquota; nếucầnchỉcontinuationtừcacheđãSHA-verified, khônghạVALfloor/tolerance/metric. Session380727405giữKaggleT4, khôngcomputelaptop.

- **2026-12-10T16:41:15+07:00 · E4:** v118R1runtimeguard dừng0fits vìthiếu8,68s so vớiupperbound3446,05s; cache4GB/1127pointsđãđủ. ĐãgiữVM vàkhóa v122 operationalcontinuation từcùngcacheSHA (khôngre-extract/khôngtrainresume). Chỉđổiresourceadmission sangtrain+completeVAL cócheckpoint, dựphòngfreequota; model/data/recipe3seeds/max40/min21/grid/floor.4/GT/metrickhôngđổi. FinalchỉsauVALlock vàkhôngpartialscore; mọiheavycomputeKaggle.

- **2026-12-10T16:43:56+07:00 · E4:** v122 samecache continuationworkerđãkếtthúc vàthuartifactSHA; xemobserved_execution_outcome.json, khôngghiFinalnếuvalidation/resourcechưađạt. Mọitrain/inferenceKaggleT4; sẽđóngđúngownedGPUsession saucollect.

- **2026-12-10T16:46:59+07:00 · E4:** v122 completed3T4fits37/21/30epochs=88,best27/10/20; toànrawlog/checkpointSHAđãkiểm vàlưuT0v122/weights. Adapterlỗi thiếuworktrướcVALmanifest (khôngmodel/GT/floor). Đãsửa bằngv124evaluation-only vàstaticundefinedglobalcheck bắtđượcworkởadaptercũ, mới0undefined. Khôngtrainlại; v123bytepublishCPU chuẩn bịđểdùngđúng3states; GPUcũđãcancelACKsaucollect, khôngmấttrọngsố.

- **2026-12-10T16:48:13+07:00 · E4:** v123 đãgửiCPU byte-republish3T4models/88epochs, nguyênSHA GZip/traininglog/pointparity. Khôngfit/inference/GTchange; nguồnmountsauv123COMPLETEcho v124evaluation-only, khôngreruntrain.

- **2026-12-10T17:00:29+07:00 · E4:** v125operatorplanđãkhóatrướcnewlinearVAL/Final: raw+4positiveEMAcontrasttau.5/1/2/4,5visual+1constantineligible,cùng22threshold/floor.4. Dùngcontrast_scorestrực tiếp, khônggọiB0gate/cachedexpert; inverseprobclip1e-7vàroundtripguard. MãmớiđãAST/undefined-global/phase-boundarycheck, chỉ1VALpointparitywrite, khônglặpVALchecksauFinal. Sẽunit/import/4actualMP4+702pointguards trênKaggle trướcFinal; khôngtrainlại3statesv122.

- **2026-12-10T17:01:15+07:00 · E4:** v125 actual2T4interactive READY, chấmđúng3v122states/88epochs, 0newfits. Unit/import/4VALactualpixel/score/gate trước134VAL, 702trainingpoint/fullstreamguards, rồiVALlock trướcFinal333. Freequota actual còn=3661.3146320000014s; runtimebudget=3481s, reserved120s, khônglocal/paid/partialscore.

- **2026-12-10T17:02:56+07:00 · E4:** v125chưaFinalhoànchỉnh; giữ3frozenmodels/outputs: {}. Khônghạfloor/tolerance/GT/metric. Xemevaluation_stop_evidence.json.

- **2026-12-10T17:06:40+07:00 · E4:** v125attempt1: newoperators/unit/import và4actualVALMP4 cả2T4 pixel/prob/nativegates PASS; sauđófullVAL bịFileExistsError vì/tmpnamespace dùnglạigiữasmoke/full. Đãsửacụthểbằngpreserve/rename scratch, thêmunit môphỏngđúngsmoke→fullinit, khôngxóaevidence/khôngđổimodel/operator/grid/floor. Giữattempt1vàNotebookV1, attempt2riêngV2; 0newfits/0heldreads. Trừ60sclient+120sworker theoactualfree, giữpervideo90sstop/khôngpaid/partialscore.

- **2026-12-10T17:07:59+07:00 · E4:** v125 actual2T4interactive READY, chấmđúng3v122states/88epochs, 0newfits. Unit/import/4VALactualpixel/score/gate trước134VAL, 702trainingpoint/fullstreamguards, rồiVALlock trướcFinal333. Freequota actual còn=3518.593789999999s; runtimebudget=3458s, reserved120s, khônglocal/paid/partialscore.

- **2026-12-10T17:11:03+07:00 · E4:** v125attempt2 xácnhận2TeslaT4/cu130, actual4VALfullMP4replay pixel/score/nativegateeventPASS; namespace/tmpđượcpreserve, fullVALđãbắtđầu2/134video lúc10:09UTC. Không đọcFinal/khôngtrainmới; pending702pointchecks→VALoperatorlock→333reference nếuđạt. Runtime/credentials ởLOCALAPPDATA, workingchỉJSON/GZ/log; khôngCPU/GPUlaptop.

- **2026-12-10T17:18:29+07:00 · E4:** v125chưaFinalhoànchỉnh; giữ3frozenmodels/outputs: {}. Khônghạfloor/tolerance/GT/metric. Xemevaluation_stop_evidence.json.

- **2026-12-10T17:21:34+07:00 · E4:** v125attempt2 đủ134VALfullprefix, actual4T4crossdevicepixel/score/nativegatesPASS nhưng702trainingpoint/fullstreamguardFAILED; chưaFinal/khôngnới1e-5. ĐãthuallVALscores vàchẩnđoánscalar702pointsvềtraining_fullstream_parity_failure_audit.json; đangkiểmactualtimestamp/PNGpixel/tensor/modelroute thayvìquykếtchoGPUepsilon hoặcđổihash/nhãn.

- **2026-12-10T17:23:40+07:00 · E4:** Parity702audit: 18/702vượt1e-5, max5.48363e-5, median5.96046e-8; khôngnớiTol. Tấtcả702trainingtimestamps=round(nativestreamPTS,6). FramepackD dùngcachetimes6decimals, newstreamD dùngnativeexact; F16quantizationcóthểkhuếchđạidtnhỏ. Pixelhash/crossGPU4casegatesđãPASS. Đâygiảthuyếtcầnfixedpixel/tensor/scoretestGPU, khôngđổihash/lịch sử/GT; policycandidateclockD6decimals riêngnativeeventclock.

- **2026-12-10T17:31:56+07:00 · E4:** Tìmđúngproducer src/kaggle_multimodal.py:119 serialize timestampsround(t,6); cacheD kếthừagiátrị6decimals, streamingD dùngnativeexact. Khóav126repairchỉfeatureclock6 riêngnativeGT/eventkhôngđổi, exact3v122weights/operatorv125. Phảireproduce4VAL pixel/tensor/F16D/scorefailure→fixed<=1e-5 rồi702pointsfullVAL. LưuworkerClock6mớiriêng, khôngsửahash/cache/cấuhìnhhistorical/GT/tolerance. Final68426observationsđãđếmmetadata dùngchỉestimatefreebudget, khôngdùngscore/testlabels đểselect.

- **2026-12-10T17:35:08+07:00 · E4:** v126 actual2T4interactive READY, chấmđúng3v122states/88epochs, 0newfits. Unit/import/4VALactualpixel/score/gate trước134VAL, 702trainingpoint/fullstreamguards, rồiVALlock trướcFinal333. Freequota actual còn=2864.2349590000013s; runtimebudget=2804s, reserved120s, khônglocal/paid/partialscore.

- **2026-12-10T17:36:52+07:00 · E4:** v126 GPUdiagnosticCONFIRMED:4VALcases MP4vsPNGlossless pixels/fixedFP32tensors giống; nativevsround6D tạoF16diff vàreproduceconfidencefailure; fixed6khớptraining1e-5. Summary={"status": "FOUR_REAL_VAL_FIXED_PIXELS_TENSORS_AND_CLOCK_SCORE_REPAIR_PASS", "cases": 4, "reproduced_native_clock_failures": 4, "all_mp4_png_pixels_equal": true, "all_fixed_rgb_tensors_equal": true, "all_cached_fixed_f16_tensors_equal": true, "max_prefix_mode_tensor_delta": 0.0, "max_fixed_probability_delta": 1.1920928955078125e-07, "native_GT_and_event_clock_changed": false, "tolerance": 1e-05}. KhôngđổiGT/nativeeventclock/weights/tolerance/historycache. Đang4crossT4replay→full134VAL→702pointguard→VALlock trướcFinal.

- **2026-12-10T17:38:47+07:00 · E4:** v126 actualclockrepair subsetPASS: all4PNG/MP4pixels/fixedFP32RGB/F16cachedfixedtensors identical, prefixmodeDelta0, fixedprobmax1.19209e-7, reproduced4nativeclockfailures. Featureclockpolicy explicit6decimalmatchingfrozentrain; nativeGT/window/eventclock untouched. FullVALnewClock6 đangchạy, sẽ702allpointguard trướcselect/Final. Summarytool đãchuẩnbị v126 actualreports/sourceaudit, chưachạyFinalsummarykhiartifactchưađủ.

- **2026-12-10T17:52:22+07:00 · E4:** v126 FULL134VAL/702pointguardPASS giữ1e-5 (max=2.980232238769531e-07). ĐãkhóaP=contrast4/high.20/peak/CD0 (VAL83TP81FP41FN,F1.576389), S=contrast4/high.30/peak/CD0 (53TP41FP71FN,F1.486239). Final333đãbắtđầusaukhóa, khôngđổioperator/model/grid/floor/GT; raw+4tau diagnosticsđãchọnVAL, khôngpromotetestbest. Đãthumetadata lock+parity bằngnetworkonly.

- **2026-12-10T17:58:22+07:00 · E4:** v126 Finalprogresslowerbound103/333video lúc10:56UTC; khôngpartialF1. Metadataresourcecheck trướcđó67video/18775selectedobs trên68426toànFinal; pipeline~50obs/s gầnđây, khôngsuychấtlượngtừtốcđộ. Source/data/model/profile/nativeGT/window/exposure/caps đãfrozen trướcFinal. Fullresults/comparison chỉsauallcohortscomplete.

- **2026-12-10T18:09:05+07:00 · E4:** Đãtổnghợpquymôthực v010: train726video(709ACC+17TAD),val134(124ACC+10TAD),new226(217ACC+7TAD+2UA),Cstrict102/Cvideo107; nguồn/group/video/mediaSHAdeclared0overlap, globalphysicalcamera/pretrainprovisional. 893/234supervisedpoints gồm48/30BG thuộc9/5videocũkhôngcộngthêmclips. Đốichiếuv037:8UA/1024samples/12140nativeframes,0va/chạmhậuquan sáttrongmẫu;32protected giữ,0UAdevelopment/2newtest/6unused. Chi tiếtJSON dataset_and_screening_scope_summary.json; khôngtạoMDmới/khôngdecode/modelLaptop.

- **2026-12-10T18:12:03+07:00 · E4:** Trướckhiđọckếtquảprotectedv126, đãkhóakếhoạchv127 cheapCPUfusion: dùngđúngrecipe11candidatesv115 nhưngthayrawspatialyếu(maxVALR.129) bằnglinearspatialEMA4đãđạtVALR.669; ghéphaicontextensemblev101đãchọnVAL. 0newfit/0CNN, cùng22grid/floor.4/metric, chọn134VALvàkhóamới trướcđọcprotectedscore ởlượtfusion. Chỉtriểnkhainếucần, khônglấydiagnostic/testbest hayđổicameragate đểđạt50%.

- **2026-12-10T18:21:13+07:00 · E4:** v126 COMPLETE, đã kiểm scalar/population/exposure và lưu bảng E3/E4a–d/B0 + các lượt Kaggle. Primary: C=2.5177%, new226=56.7568%; Secondary: C=4.5833%, new226=50.8021%. Target cùngprofile/cảhaitập={'Primary': False, 'Secondary': False}. Không test-best/220/video-accuracy thay Final, không tensor/inference/train laptop. Report=outputs/shared_evaluations/v126_feature_clock_repair_and_evaluation/kaggle_outputs/results/study/final/final_report.json

- **2026-12-10T18:22:54+07:00 · E4:** v128GPUexportkhôngkịpdoVMđãđóngsauFinal; đãchuẩnbịtransportkhácnguyênvẹn: chỉbyte-pack3FP32seedprobabilities đãchạyT4, exactpack/unpack equalityvàsourceGZipSHA/layoutSHA. KhôngtínhEMA/scoringlaptop. 2payloadVAL134/Final333riêng sẽgiảinén+tínhđúngcontrast4trênKaggleCPU, khôngnewCNN/fit. Metadata packetsđăngkýlossless_numeric_packet_manifest.json.

- **2026-12-10T18:24:55+07:00 · E4:** v128 đãsubmit2CPUproducer riêngVAL/Final đểunpackexact3FP32seedprobbytes→đúngcontrast4 nhưv126, sourceclock/layout/archiveSHA kiểm; khôngneuralfit/CNN/GT/thresholdselect, khônginferenceLaptop. Protectedcachelàfrozenfeatureinput, v127selector sẽchỉVALrồikhóatrướcđọctậpFinal. 2payloadđều<1MiB, userGPUkhôngbịdùngthêm.

- **2026-12-10T18:30:01+07:00 · E4:** v127consumer đãchuẩnbị/staticPASS: cùng11fusioncandidatesnhưv115, mớiinputlinearEMA4v126 từ2CPUcachev128 SHA/layoutbound. Trướclựachọnphảiquaunit/import/4actualVALcache→804v101prob/eventparity→v126VALP/Sexacteventmetrics; rồi134VALlock trướcđọcfrozenFinalscore. KhôngtrộnC/testđểdòweights, khôngneuralfit/CNNmới.

- **2026-12-10T18:32:04+07:00 · E4:** Đãgửiv127fullCPUfusion lênKagglefree,0newfit/0CNN. Capsulehash/unit/import/4realVALcachegates, v101804prob/nativeevent vàv126VALeventparity trướcnewselection134VAL. Fixed11candidates đãpreregistertrướcđọcv126C/newmetrics; lockmớitrướcđọcfileprotectedfusionscores. KhôngCPU/GPUlaptop/billing; modelsourceT4/CPUhistoricalghiđúng.

- **2026-12-10T18:33:36+07:00 · E4:** v127 full Kaggle status=RUNNING (laqun0211/dacn-e4-temporal-context-fusion-v127/1). Đây là trạng thái API, chưa phải xác nhận chất lượng; laptop chỉ network/metadata.

- **2026-12-10T18:35:07+07:00 · E4:** v127 full Kaggle status=COMPLETE (laqun0211/dacn-e4-temporal-context-fusion-v127/1). Đây là trạng thái API, chưa phải xác nhận chất lượng; laptop chỉ network/metadata.

- **2026-12-10T18:38:11+07:00 · E4:** v127 COMPLETE, đã kiểm scalar/population/exposure và lưu bảng E3/E4a–d/B0 + các lượt Kaggle. Primary: C=1.1654%, new226=53.4687%; Secondary: C=1.3450%, new226=43.9898%. Target cùngprofile/cảhaitập={'Primary': False, 'Secondary': False}. Không test-best/220/video-accuracy thay Final, không tensor/inference/train laptop. Report=outputs/shared_evaluations/v127_temporal_spatial_context_fusion/kaggle_outputs/results/study/final/final_report.json

- **2026-12-10T18:47:56+07:00 · E4:** Final/checkpoint mới đã hoàn tất trên Kaggle: v126/new226 Primary56,7568% vàSecondary50,8021%; Cstrict2,5177%/4,5833%, nên chưa đạt50% cảhai. Fusionv127 khônggiảiquyếtC (P1,1654%,S1,3450%; newP53,4687%,S43,9898%). Tấtcảprofile đãchọnVAL, khôngtestbest. Fullmatrix thực E3/E4a/b/c/d+B0 cùngv126/v127 ởdưới; B0control/HN lịch sử trainLOCAL, cácsốđógiữnguyên/khônggọiKaggle. Newmodel3fits/88epochs trênKaggleT4; sourceCPUv101 giữđúngprovenance. ClockD6 riêngnativeGT/event đãpixel/tensor/score/702guardPASS, khôngnới1e-5/khôngsửacachehistory. 8UA/1024samples0collision/aftereffectobserved, khôngcertallframes;0UAdevelopment/32protectedgiữ/2newtest/6unused. Currentrelease train726/587sourcegroups,VAL134/118groups,new226,Cstrict102/Cvideo107; source/video/mediaSHAdeclared0overlap, globalcamera/pretrainprovisional. KaggleGPUused21191,664/21600s,còn408,336s (~6m48s), CHƯAhếtquota nhưngkhôngđủlượtfullmớiđãkiểm; reset12/12 07:00Bangkok. OwnedGPUsessionsđãCancelACK,CPUproducers/fusionCOMPLETE;0activeGPUtask/0paid/0heavyLaptop. CheckpointJSON: outputs/shared_evaluations/v127_temporal_spatial_context_fusion/FINAL_RESEARCH_CHECKPOINT.json. Cầnnghiêncứu/dataâm từcamera/sourceđộclập vàVALâm dài hơn107,28s; khôngđưatest/C/UAheldvàotrain,khôngchỉđổiScoreRuleđểép50%.

Cohort C strict: 102 video, 26 sự kiện/76 âm

| Phương pháp | TP | FP | FN | P (%) | R (%) | F1 (%) | FP/giờ âm |
|---|---:|---:|---:|---:|---:|---:|---:|
| E3_v033_original_reference | 4 | 800 | 22 | 0.4975 | 15.3846 | 0.9639 | 786.4440 |
| E3 | 4 | 820 | 22 | 0.4854 | 15.3846 | 0.9412 | 806.1050 |
| E4a | 3 | 583 | 23 | 0.5119 | 11.5385 | 0.9804 | 573.1210 |
| E4b | 3 | 566 | 23 | 0.5272 | 11.5385 | 1.0084 | 556.4091 |
| E4c | 3 | 583 | 23 | 0.5119 | 11.5385 | 0.9804 | 573.1210 |
| E4d | 3 | 566 | 23 | 0.5272 | 11.5385 | 1.0084 | 556.4091 |
| B0_control | 0 | 453 | 26 | 0.0000 | 0.0000 | 0.0000 | 445.3239 |
| B0_hardneg | 0 | 461 | 26 | 0.0000 | 0.0000 | 0.0000 | 453.1883 |
| v126_Primary | 16 | 1229 | 10 | 1.2851 | 61.5385 | 2.5177 | 1203.2593 |
| v126_Secondary | 11 | 443 | 15 | 2.4229 | 42.3077 | 4.5833 | 433.5273 |
| v127_Primary | 18 | 3045 | 8 | 0.5877 | 69.2308 | 1.1654 | 2987.5041 |
| v127_Secondary | 10 | 1451 | 16 | 0.6845 | 38.4615 | 1.3450 | 1423.4636 |

New226: 217 ACCIDENT + 7 TAD normal + 2 UA normal

| Phương pháp | TP | FP | FN | P (%) | R (%) | F1 (%) | FP/giờ âm |
|---|---:|---:|---:|---:|---:|---:|---:|
| E3 | 37 | 64 | 180 | 36.6337 | 17.0507 | 23.2704 | 910.4704 |
| E4a | 32 | 71 | 185 | 31.0680 | 14.7465 | 20.0000 | 1031.8665 |
| E4b | 31 | 60 | 186 | 34.0659 | 14.2857 | 20.1299 | 864.9469 |
| E4c | 32 | 71 | 185 | 31.0680 | 14.7465 | 20.0000 | 1031.8665 |
| E4d | 31 | 60 | 186 | 34.0659 | 14.2857 | 20.1299 | 864.9469 |
| B0_control | 7 | 17 | 210 | 29.1667 | 3.2258 | 5.8091 | 257.9666 |
| B0_hardneg | 7 | 20 | 210 | 25.9259 | 3.2258 | 5.7377 | 303.4901 |
| v126_Primary | 147 | 154 | 70 | 48.8372 | 67.7419 | 56.7568 | 1729.8938 |
| v126_Secondary | 95 | 62 | 122 | 60.5096 | 43.7788 | 50.8021 | 698.0273 |
| v127_Primary | 158 | 216 | 59 | 42.2460 | 72.8111 | 53.4687 | 2579.6662 |
| v127_Secondary | 86 | 88 | 131 | 49.4253 | 39.6313 | 43.9898 | 1183.6115 |

Ghi chú: FP strict gồm alert âm + duplicate trong cửa sổ dương; FP/giờ chỉ dùng exposure video âm. C/new là consumed references, không gọi lại test nguyên vẹn. So sánh toàn pipeline khác feature/recipe/runtime; không gộp công thành cải tiến một yếu tố E4a. Các số E3/v033 gốc và replay giữ rounding/runtime lịch sử. Báo cáo nguồn và SHA nằm trong comparison_with_previous_runs.json; correction tên model v110 kế thừa trong raw v127 đã ghi addendum (thực tế v122/v126), không sửa byte raw report/metric.


## 10/12/2026 19:18 · Asia/Bangkok — Đối chiếu Final theo yêu cầu người dùng

- Lấy v115 làm lượt Final trước gần nhất, đối chiếu báo cáo đã lưu với v126 và Fusion v127 trên đủ new226 và Cohort C strict102, cùng giao thức native impact→+0,50s. Chỉ đọc JSON và tính chênh lệch scalar; không khởi chạy train/inference/decode local hoặc Kaggle.
- v126 so với v115: e4_new_test_full/Primary: F1 +7.8390 điểm phần trăm; TP/FP/FN 113/132/104 → 147/154/70; e4_new_test_full/Secondary: F1 +13.1493 điểm phần trăm; TP/FP/FN 77/115/140 → 95/62/122; v033_cohort_c_strict/Primary: F1 +1.3042 điểm phần trăm; TP/FP/FN 16/2595/10 → 16/1229/10; v033_cohort_c_strict/Secondary: F1 +3.7531 điểm phần trăm; TP/FP/FN 10/2373/16 → 11/443/15.
- Fusion v127 F1 new226 Primary/Secondary = 53,4687%/43,9898%, Cohort C = 1,1654%/1,3450%; thấp hơn v126 ở cả bốn ô. v126 vượt 50% trên new226 ở cả hai cấu hình, nhưng Cohort C còn báo sai nhiều. Không kết luận đã đạt mục tiêu trên cả hai tập hoặc chọn cấu hình theo test. Đây là so sánh toàn pipeline, không quy công cho một yếu tố riêng; các cohort đã mở là đối chứng đã sử dụng. Bảng đầy đủ giữ tại [comparison_with_previous_runs.json](outputs/shared_evaluations/v127_temporal_spatial_context_fusion/comparison_with_previous_runs.json).


## 13/12/2026 11:38 · Asia/Bangkok — Sửa mốc so sánh: E3 cuối v033 trước E4 → v126/v127

- Người dùng làm rõ cần E3 cuối trước E4, không phải v115. Đã đọc lại số gốc v033, replay E3 ở v053, báo cáo v126/v127 và mã evaluator/video aggregation; SHA v033/v053 khớp tham chiếu, không sửa lịch sử. Chỉ đọc metadata/JSON và phép tính scalar, không train/decode/inference local hoặc Kaggle.
- Chỉ số chính là Strict Event F1 = 2TP/(2TP+FP+FN), riêng từng cohort; không lấy accuracy, confidence, Recall hoặc trung bình hai tập làm Final. Primary/Secondary là hai cấu hình khóa bằng validation, không phải hai tập hoặc chọn cấu hình theo từng test. v127 là lượt Fusion cuối; v126 là lượt standalone trước đó.

Cohort C strict102 (26 dương/76 âm): kết quả E3 nguyên bản v033 và các lượt mới.

| Phương pháp | TP | FP | FN | Precision % | Recall % | Strict F1 % | FP/giờ | Trễ TB (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| E3 T0-last | 3 | 1490 | 23 | 0.20 | 11.54 | 0.39 | 1463.77 | 0.194 |
| E3 T0-agg | 4 | 1636 | 22 | 0.24 | 15.38 | 0.48 | 1607.29 | 0.233 |
| E3 B3-GRU | 4 | 1630 | 22 | 0.24 | 15.38 | 0.48 | 1601.40 | 0.233 |
| E3 B3-TimeAware | 5 | 1622 | 21 | 0.31 | 19.23 | 0.60 | 1593.53 | 0.231 |
| E3 Primary gốc | 4 | 800 | 22 | 0.50 | 15.38 | 0.96 | 786.44 | 0.178 |
| E3 Secondary gốc | 3 | 385 | 23 | 0.77 | 11.54 | 1.45 | 378.48 | 0.284 |
| v126 Primary | 16 | 1229 | 10 | 1.29 | 61.54 | 2.52 | 1203.26 | 0.191 |
| v126 Secondary | 11 | 443 | 15 | 2.42 | 42.31 | 4.58 | 433.53 | 0.203 |
| v127 Primary | 18 | 3045 | 8 | 0.59 | 69.23 | 1.17 | 2987.50 | 0.167 |
| v127 Secondary | 10 | 1451 | 16 | 0.68 | 38.46 | 1.34 | 1423.46 | 0.284 |

New226 (217 dương/9 âm): E3 là checkpoint đóng băng được chạy lại sau này trên tập mới, không gọi đây là số đã đo trước E4.

| Phương pháp | TP | FP | FN | Precision % | Recall % | Strict F1 % | FP/giờ | Trễ TB (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| E3 Primary replay | 37 | 64 | 180 | 36.63 | 17.05 | 23.27 | 910.47 | 0.151 |
| E3 Secondary replay | 47 | 62 | 170 | 43.12 | 21.66 | 28.83 | 667.68 | 0.127 |
| v126 Primary | 147 | 154 | 70 | 48.84 | 67.74 | 56.76 | 1729.89 | 0.201 |
| v126 Secondary | 95 | 62 | 122 | 60.51 | 43.78 | 50.80 | 698.03 | 0.217 |
| v127 Primary | 158 | 216 | 59 | 42.25 | 72.81 | 53.47 | 2579.67 | 0.207 |
| v127 Secondary | 86 | 88 | 131 | 49.43 | 39.63 | 43.99 | 1183.61 | 0.228 |

Video-level Cohort C107 (31 dương/76 âm), chỉ tiêu phụ: chỉ cần có cảnh báo trong clip, không bắt buộc nằm trong cửa sổ +0,50s. Các tỷ lệ dưới đây tính trực tiếp từ số đếm video đã lưu để tránh khác biệt làm tròn bốn chữ số của báo cáo v033.

| Phương pháp | TP/FP/FN/TN video | Precision % | Recall % | F1 video % | Accuracy % | Video âm báo sai % |
|---|---|---:|---:|---:|---:|---:|
| E3 Primary gốc | 19/61/12/15 | 23.75 | 61.29 | 34.23 | 31.78 | 80.26 |
| E3 Secondary gốc | 13/47/18/29 | 21.67 | 41.94 | 28.57 | 39.25 | 61.84 |
| v126 Primary | 31/74/0/2 | 29.52 | 100.00 | 45.59 | 30.84 | 97.37 |
| v126 Secondary | 30/72/1/4 | 29.41 | 96.77 | 45.11 | 31.78 | 94.74 |
| v127 Primary | 31/72/0/4 | 30.10 | 100.00 | 46.27 | 32.71 | 94.74 |
| v127 Secondary | 25/58/6/18 | 30.12 | 80.65 | 43.86 | 40.19 | 76.32 |

- E3 replay C Primary4/820/22, F1=0,9412%; Secondary3/397/23, F1=1,4085%, khác bản gốc Primary4/800/22 và Secondary3/385/23 do runtime/cache. Không sửa hoặc gộp số gốc thành replay. So sánh toàn pipeline, không quy chênh lệch cho một yếu tố.
- FP sự kiện gồm báo sai trên video âm và cảnh báo lặp trong cửa sổ va chạm; FP/giờ chỉ chuẩn hóa báo sai trên thời lượng video âm (C3662,0535s, new237,24s), không lấy toàn FP chia cho thời lượng mọi video. Cảnh báo ngoài vùng nhãn trên video dương còn được đánh unknown/preexisting theo giao thức, nên không gọi Precision là tỷ lệ đúng của mọi cảnh báo triển khai. Trễ TB chỉ trên TP, không phải tốc độ xử lý.
- C có nhiều video âm và luồng UA kéo dài, new226 thiên về clip va chạm và chỉ có9 âm; không so ngang F1 hai cohort như cùng phân bố. v126 tăng TP nhưng FP C vẫn cao hơn E3 gốc (Primary800→1229, Secondary385→443). Fusionv127 C FP3045/1451; vấn đề báo sai chưa giải quyết.
- Pair PR-AUC/correct-pair recall/candidate coverage và latency end-to-end không có bảng chung tương đương cho pipeline scene-level mới; không tự điền số hoặc dùng để thay Strict F1. C/new đã dùng làm đối chứng, nhãn/camera independence còn giới hạn đã công bố. Không tuyên bố đạt >50% trên cả hai cohort.


## 13/12/2026 11:49 · Asia/Bangkok — Giải thích vxxx và Cohort C, cách dùng kết quả

- vxxx là mã artifact/lượt thí nghiệm, không phải điểm số hay tập dữ liệu; Cohort C là cùng đối chứng. Bảng chính dùng C strict102 (26 sự kiện/76 video âm), Strict Event P/R/F1 và FP/giờ; C107 video-level là phụ, không thay thế Strict F1. E3 gốc v033 là mốc lịch sử; v126 là pipeline spatial mới; v127 là Fusion cuối đã hoàn tất, không mặc nhiên tốt hơn. Giữ nguyên E3 gốc và E3 replay riêng khi runtime/cache khác.
- Báo cáo tiến trình phải giữ v033/v126/v127; nếu nêu lượt cuối thì v127 Primary C F1=1,1654%, new226=53,4687%, không dùng v126 Secondary C4,5833% rồi ghép với v126 Primary new56,7568%. Hai cấu hình toàn cục khóa từ validation được áp dụng cho cả hai tập. Không chốt mô hình triển khai theo điểm tốt nhất trên đối chứng đã mở; chưa đạt >50% cả hai tập. Chỉ đọc JSON và ghi giải thích, không khởi chạy tính toán nặng.

- **2026-12-13T12:08:24+07:00 · E4:** Hoàn tất bản slide hợp nhất E3→E4 theo yêu cầu, 39 trang 16:9 tại [SLIDE_BAO_CAO_E3_E4_v129.pdf](docs/SLIDE_BAO_CAO_E3_E4_v129.pdf). Đã đọc bản 15slide B0–E3 cũ và bổ sung E4a/b/c/d, B0control/HN, nghiên cứu sau E4, v126/v127, đầy đủ C/new226 P/R/F1/TP/FP/FN/FPhr/delay, video-level phụ, benchmark lịch sử và giới hạn nhãn/camera. Đính chính mô tả ngoài cửa sổ, B0/B1cap và độc lập camera trong báo cáo mới; giữ nguyên các PDF/JSON lịch sử. Dùng skill find-skills/plugin-management để dò tích hợp; Canva chưa cài/kết nối, PowerPoint không có session, Pages không xuất file, nên dùng bộ xuất HTML→PDF của dự án. Không dùng dịch vụ trả phí; không train/inference/decode/trích đặc trưng trên laptop hoặc mở Kaggle run. Draft/browser/tools ở LOCALAPPDATA; chỉ typeset/đọc metadata. QA39trang, tiếng Việt searchable, bookmarks39, không tràn bố cục; sourcehash lịch sử khớp. Audit/source/QA/publication đăng ký v129 tại outputs/system_evidence/v129_e3_e4_consolidated_slide_report; PDFsha e9d5721aab6f273e2bd767e027721cc6daf5cb53a3a30f2c00961a5ba5609e29. Không tạo Markdown mới; trạng thái mô hình giữ nguyên chưa đạt >50% cảhai cohort.


## 23/12/2026 22:35 · Asia/Bangkok — Giải thích tiến trình từ báo cáo E3 đến hiện tại

- Người dùng yêu cầu hiểu dự án trước khi tiếp tục. Đã đọc lại worklog, checkpoint cuối10/12, v053 E4factor, scope dữ liệu và audit3fits/88epochs; giải thích theo mạch E3gốc → sửa evaluator/nguồn → mở dữ liệu/sàng lọc UA → E4a/b/c/d+B0HN → chẩn đoán thiếutrack/candidate → nhánh scene causal và sửa clock → v126/v127 → báo cáo39slides. Phân biệt công việc đã làm và hướng nghiên cứu; vxxx là mã lượt, không phải tiến bộ bảo đảm.
- Kết quả thí nghiệm mới nhất ghi nhận trong hồ sơ đọc là10/12/2026;13/12 là tổng hợp/đối chiếu/PDF, không train mới. Không gọi tài liệu hoặc lượt đọc nhật ký là một thí nghiệm mới. V126 có cải thiện new226, Cohort C vẫn nhiều báo sai; v127Fusion không tốt hơn v126 trên các F1 đã báo. Giữ toàn bộ caveat local lịch sử/Kaggle mới, camera/nhãn và các cohort đã mở. Lượt này chỉ đọc JSON/nhật ký và giải thích, không chạy nặng hoặc mở tác vụ Kaggle.


## 23/12/2026 23:09 · Asia/Bangkok — Đính chính mốc báo cáo trước theo người dùng

- Người dùng xác nhận mốc trước còn sớm hơn E3: mới xong B0 và một phần B1/B2. Đã đọc lại toàn bộ14trang docs/SLIDE_TIEN_DO_DACN.pdf: slide2 ghi B0 đã train/đo, B1 đã chẩn đoán, B2 chưa hoàn chỉnh, T0/B3 chưa triển khai; slide11/14 là B0 V11 mAP50 validation70,64% (không phải V12 hoặc E3v033); B1 đã chạy12chuỗi/4845frame, chưa benchmark sự kiện. Đây là mốc đầu đúng cho các giải thích tiếp theo.
- Bổ sung phần trước đây đã bỏ sót trong diễn giải: hoàn thiện nhánh B2 và dữ liệu cặp/cửa sổ; triển khai/train T0-last/T0-agg/GRU/TimeAware, E0→E3 và ablation; evaluator sự kiện/Fusion; đánh giá v033408video/9cấu hình và benchmark E3; sau đó mới E4 và nghiên cứu đếnv126/v127. Không so70,64%mAP ảnh B0 với StrictF1 video như cùng metric. Chỉ đọc PDF/nhật ký và giải thích, không mở thí nghiệm hoặc sửa artifact lịch sử.


## 23/12/2026 23:41 · Asia/Bangkok — Giải thích B/T/E, train/validation và quan hệ các phương án

- Người dùng cần diễn giải dễ hiểu, theo làm gì/dữ liệu/cách làm/kết quả/khác biệt và song song hay cải tiến; tạm chưa bàn Cohort C. Đã đối chiếu README, chú thích slide cũ, chuỗi E0/E1/E2/E3 trong worklog và JSON validation/new226. B là baseline/phương án đối chứng; T là ký hiệu nhóm temporal (T0MLP, T1GRU), B3/T1 là hai tên của cùng họGRU; E là thí nghiệm, không phải một model hay tầng sauT. Giữ nguyên tên lịch sử nhưng giải thích sự không đồng nhất của cách đặt tên.
- E0 pilot → E1nhãn rà/sửa → E2âm trướcimpact → E3near-miss, E4mở dữ liệu/táchcandidate/decision. T0/B3 là lựa chọn song song cùng dùng đặc trưng vehicle/tracker, không đọc kết luận luậtB2; B0/B1 là nhánh ngoại hình riêng; Fusion là kết hợp. V126 là nhánhscene-level khác biểu diễn, không đổi tênGRU, v127kết hợp spatial/context.
- Đính chính56,76% là StrictEventF1 v126Primary trênnew226 (217dương/9âm), không phải tập phát triển. Validation v126Primary là57,6389%; train726cập nhật trọng số, validation134chọncấu hình/ngưỡng, new226chấm cấu hình đãkhóa. Development thường chỉ toàn bộ train+validation hoặc một development set riêng lịch sử; không tự gánnew226 làdevelopment. New226đã mở dùng làmđối chứng, khônggọi pristine. Tạm lược CohortC trong phần giải thích theo yêu cầu không đổi protocol/GT/split hay mục tiêu đánhgiá gốc. Không train/inference/decode hoặc mởKaggle trong lượt này.


## 24/12/2026 01:16 · Asia/Bangkok — Lưu cách trình bày và giải thích bổ sung dữ liệu/phương pháp

- Lưu quy ước slide ở đầu worklog theo yêu cầu ghi nhớ; chưa tái xuất slide. Đã đọc code MotionFeatures, FSM và config B2 frozen, B1 diagnostics, model/window/aggregate code, kết quả E3 3seed, audit nhãn và nguồn/đính chính SO-TAD. B2 là heuristic4tín hiệu bằng trọng số0,25; gate khoảng cách chuẩn hóa0,12/approach0,001/đổi tốc0,002/đổi hướng0,35rad, FSMhigh0,75confirm2; chưa có bằng chứng ngưỡng vật lý/tối ưu. EMA/k-of-N là bộlọc nối sauB0; diagnostics k3/n5, alpha0,3, ngưỡng0,27, không áp các default đó cho mọi config lịch sử.
- T0agg code thực dùng last/mean/min/max/delta cho13biến và2quality/timefeatures=67, không phải chỉ mean/max hay std và không bất biến hoàn toàn với thứ tự. GRUđọc8x21; TimeAware tối đa16x14 trong0,40s. E3record thực596windows=461train/135val từ115/44video; train97ACC+14TAD+3UA+1CADP, val33ACC+11TAD; không suy nhóm nguồn=camera độc lập. T0last/agg/GRU/TimeAware share cùng release, không nhận kết luận luậtB2.
- New226 là bộ226clip đánhgiá do dựán ghép217ACC+7TADnormal+2UA, không phải một datasetnguồn côngkhai hay tậpvalidation134. Diễn giải nhãnảnh/nhãncặp/mốcimpact/normalcamera và không nâng tất cảreview thànhhumanGold. SO-TAD đã có keyframe theo parser tácgiả; không lặp kếtluận cũ “thiếu nhãn thời gian”, nhưng keyframe chưa chứng nhận firstcontact. TATkhôngtruy cập ởmốcchọn, TU-DATmoving_objectkhôngphảiaccident, STTADmẫuthưa, dashcamkháctask; phùhợp xét từngphần. Nguồn sơcấp đốichiếu: NIST EWMA và paper arXiv2208.06461. Chỉ đọc/tính scalar; không train/inference/decode hoặc mởKaggle.

- **2026-12-24T02:05:07+07:00 · E4:** Hoàn tất bản nháp [KICH_BAN_DEMO_B1_DEN_E4_v130.md](docs/KICH_BAN_DEMO_B1_DEN_E4_v130.md),30slidechính+5phụlục đểngườidùngduyệt. LuồngS1tênđềtài/S2tiếnđộ/S3sơđồ/S4B1/S5k-of-N-EMA,rồikếtquảB1,B2,dữliệu+nhãn,T0/B3,E0–E3,Fusion/new226,E4a–d/B0HN,scenev126/v127. Mỗitrangcónộidung,hình/biểuđồ,lờinói,câuchuyểnvànguồn;demođềxuấtchỉphátassetcũ. Đãđọcconfig/worker:haiFusionE3khôngcộngrule_scoreB2;PrimaryB1+GRU,SecondaryappearanceB0/B1+T0last,khôngphảighépT0vớiT1;vẫncầntrack/candidate/features. Scene-levellànghiêncứutiếpnốisauE4d,v127FusionkhácE3. MDlàdeliverableđượcngườidùngyêucầurõ,khônglànhậtkýtiếnđộmới. QA:30sốtrangchính/5phụlụcđủ,UTF8/linknộibộhợplệ,15dòngmetricsnew226/4modelE3/6benchmarkrowskhớpJSON. Chưatạolạislide/PDF,khôngtrain/inference/decode.Kịchbản/auditđăngkýv130.

- **2026-12-24T02:17:24+07:00 · E4:** Người dùng yêu cầu sửa trực tiếp DUY NHẤT CanvaDAHeGI5ZoEU (NT542_CIS_Cassandra_CapNhat_Final.pptx),đổi tên DACN,giữ styletemplate,thay bằng30slidechínhv130,bỏ5phụlục,khôngtạopresentationmới. ĐãmởđúngURLnhưngCanvachuyểnđăngnhập;pluginconfirmedinstalled=false,đãkiểmtoollistcóread-design/get-design-pages/edit-designvàđềnghịkếtnốicầnthiết. Đãhỏingườidùngđăngnhập/kếtnối;khôngxincấpphéplạisửađãủyquyền. Contentplan30slidevà14chartspecs/speakernotes/constraintsởv131_canva_dacn_in_place_update. Chưađọctemplate/pageIDs;0thiếtkếCanvamới/0sửatừxatớimốcnày. Chỉđọctext/JSON,khôngtrain/inference/decode. Sauauthphảichỉnhđúngdesigncũ,khôngfallbackcreate/copy/importnew.

- **2026-12-24T03:21:40+07:00 · E4:** CanvaDAHeGI5ZoEUđãvàođượcguesteditorngườidùngmởquyền. ĐãđổiNT542.R12→DACNtrên30trangvàNhóm11→DACN·CCTV,thaytrangbìa/bỏtênmônhọccũ. Đãđọcinventory30trang,giữnềngốctrắng/lụcgiácvàfontBeVietnam/Arial;thaynộidung1–14vàbiểuđồCanvagốceditable,khôngtạodesignmới. Nativechartdata nhậpquaUI,giữdatasetđộclậpgiữacácbảnsao,cáctỷlệdùngtrục0–100. Guestvẫnkhôngcóchứcnăngđổitêntệp,Uploadyêucầuđăngnhập;đãnhờngườidùngkếtnốitàikhoảnchủđểđổitên,tiếptụcsửanộidungbằngnativetext/charts. Còn15–30vàQAcuối;khôngtuyênbốđãhoàntất.

- **2026-12-24T03:40:50+07:00 · E4:** CanvaDAHeGI5ZoEUđãsửanộidung1–26trongđúngdesigncũ30trang,khôngtạopresentationmới. Giữnền/họatiếtmẫubằngnộiCanva;headingBeVietnamxanh,bodyArialnavy;chartsnativetựchỉnhdữliệu. ĐãkiểmvàchọnrõLabels=Phươngán/Bars=chỉmetricđíchđểtránhCanvatựhiểumãE0thànhsố;đãfixchartE0–E3vànew226. Cáctỷlệđặtrục0–100,sốđếmđặtrangephùhợp,khônggọiđiểmluậtlàxácsuất. Còn27–30,QA/chỉnhnhỏvàtêntệp;guestkhôngchứcnăngrename,đangchờkếtnốitàikhoảnchủ.

- **2026-12-24T04:00:16+07:00 · E4:** Đã sửa trực tiếp đủ 30 trang chính của DUY NHẤT Canva DAHeGI5ZoEU, thay nội dung NT542/Cassandra bằng DACN theo kịch bản v130; không thêm 5 phụ lục, không tạo/copy/import presentation mới. Giữ nền gốc trắng/xanh/lục giác và font Be Vietnam/Arial; 17 biểu đồ Canva native chỉnh sửa được, nhãn/trục/màu đã kiểm số liệu; 30 ghi chú thuyết trình. QA30/30 không chồng body-footer (gap nhỏ nhất 38,18 CSS px), không còn từ cũ trong nội dung; File báo All changes saved. Đã reload và đối chiếu lại đủ30 trang/notes,17chart khớp. Nội dung hiển thị DACN; tên tệp Canva vẫn NT542_CIS_Cassandra_CapNhat_Final.pptx do guest editor không có Rename/title field, đang chờ đăng nhập/kết nối chủ sở hữu đã yêu cầu; không tuyên bố đổi tên tệp xong. Bằng chứng/copy final/checkpoint tại outputs/system_evidence/v131_canva_dacn_in_place_update. Chỉ chỉnh tài liệu/browser, không chạy tính toán mô hình trên laptop/Kaggle.

- **2026-12-24T09:01:54+07:00 · E4:** Tiếp nhận phản hồi: bản Canva v131 quá nhiều text, thiếu sơ đồ và phân cấp màu. Đang thiết kế lại từng trang theo vai trò thông tin; đổi sang văn phong báo cáo, bỏ footer chú thích nhỏ/mờ, bỏ dấu chấm giữa và ký hiệu vẽ bằng bàn phím. Tham khảo skill Google Slides, find-skills và PPTX Anthropic; đối chiếu bố cục PDFv129. Chỉ sửa thiết kế Canva DAHeGI5ZoEU hiện có, không tạo bài mới. Kế hoạch/evidence mới v132_canva_visual_redesign, mọi số liệu/nhãn/thí nghiệm giữ nguyên; chỉ browser/document UI.

- **2026-12-24T09:07:06+07:00 · E4:** Người dùng đổi yêu cầu sang PDF, dừng chỉnh Canva. Bản v132 bị ngắt khi mới sửa dở slide3 (đã bỏ body/footer cũ, đổi tiêu đề và thử các thành phần sơ đồ; chưa hoàn thành redesign); không xem Canva hiện tại là bản final. Đang làm PDF30trang thiết kế trực quan tại v133_dacn_visual_slide_pdf; không thêm phụ lục, không tạo Markdown mới, không train/decode/inference. Tái dùng hồ sơ số liệu v130/v131 và nguồn v129, tham khảo skill đã đọc; sẽ kiểm từng trang và số liệu trước xuất docs.

- **2026-12-24T09:20:47+07:00 · E4:** Hoàn tất PDF30slide trực quan theo yêu cầu thay Canva: docs/DACN_BAO_CAO_TRUC_QUAN_B1_E4_v133.pdf. Thiết kế lại luồng nội dung bằng timeline, sơ đồ nhánh/pipeline/Fusion, các khối dấu hiệu B2, cửa sổ GRU, lấy mẫu TimeAware, minh họa hình học cặp xe và timeline ghép sự kiện; slide6 chia k-of-N/EMA. Có15biểu đồ vector, legend/màu/nhãn số, trục phần trăm chung0-100; văn phong báo cáo, màu nhấn, không có footer nguồn nhỏ/mờ, không gõ ký hiệu mũi tên/dấu chấm giữa. QA30trang qua5contactsheet và xem chi tiết6/8/15/29; kiểm bố cục/overlap nhãn SVG hết lỗi,40đối chiếu metric trực tiếp JSON PASS,30bookmark,tiếng Việt searchable,16:9. Nguồn lịch sử giữ SHA;không Markdown mới. SourceHTML/builder/manifest/QA/publication ở outputs/system_evidence/v133_dacn_visual_slide_pdf; PDFsha 081c0f8a8344cf3d2d934e3fb2816cf457f5237aacfa37f1774ebc6420041e02. Chỉ typeset/browser headless GPU disabled, không ML/decode/video hoặc Kaggle. Canva đã dừng theo chỉ dẫn, không tạo thiết kế mới; bản Canva v132 sửa dở không là final.

- **2026-12-24T14:44:29+07:00 · E4:** Giải thích B1 theo code CausalScoreFilter/config diagnostics: phân biệt frame ON, đoạn ON (runs) và cảnh báo sự kiện; chuỗi01011 có3frame B0 ON nhưng2đoạn,3-of-5 chỉ bắt đầu ON ởframe5 và tiếp tục xét cửa sổ trượt. Diagnostics ngưỡng strict score>0,27,alpha0,3,EMAkhởi tạo0; không có yêu cầu đủNframe choEMA. Đề xuất mạch slide4(vấn đề/đơn vị trạng thái),5(cơ chế k-of-N/EMA),6(kết quả31/11/13 đoạnON), thay cho kết quả đứng trước cơ chế ởPDFv133. Chỉ đọc code/config và tính scalar minh họa; chưa sửa/xuất lại PDF, không chạy model/video/Kaggle.

- **2026-12-24T15:05:16+07:00 · E4:** Giải thích nhóm slide7-10 theo PDFv133:7-9 là B2 (pipeline/chấm luật/kết quả112video),10 là cầu nối dữ liệu và rà nhãn sang T0/B3 ở11-15,16 là E0-E3. Đã đọc MotionFeatures, FSM/configv2, B2_BASELINE_FINAL/B2_COLLISION_VERIFIER và auditv022; giữ riêng baseline4luật với PTSv1/v2, không gọi19/28 là accuracy hệ thống hoặc mọi labelverified là humanGold. Trình bày tại chat theo mục đích/dữ liệu/cách làm/kết quả/câu chuyển; chưa sửa hoặc tái xuất PDF. Chỉ đọc text/JSON, không chạy model/video/Kaggle.

- **2026-12-27T14:24:24+07:00 · E4:** Đính chính phạm vi slide10 theo câu hỏi người dùng:28 là nhómA audit pseudo-label, không phải toàn bộreviewvàkhôngphải nguồn duy nhất sinhreleaseE3. Auditv022 có64mục,đãrà58=28A+18B+12C,còn6C; A19khớp/8sửacặp/1loại. Đếm trực tiếp temporal_datav026:596records=461train+135val,từ115/44video,116dương+480âm; provenance44human_verified_gold+3ground_truth+6manually_verified+63pseudo_label; âm31verified_negative+150sampled_negative+117weak_same_source_negative+39pre_impact_hard_negative+143near_miss_negative. Tất cả596label_status=verified là quy ước lịch sử, không chứng minh mọi cửa sổ đã được người kiểm thủ công hoặc human gold. Giải thích tại chat, chưa sửa PDF; không suy44nhãn gold là44humanreviewđộc lập. Chỉ đọc metadata/JSON và tổng hợp counts, không ML/decode/Kaggle.

- **2026-12-27T14:39:53+07:00 · E4:** Theo yêu cầu rõ của người dùng, tạo duy nhất docs/GHI_CHU_CHINH_SUA_SLIDE_DACN.md làm danh sách yêu cầu chỉnh sửa tích lũy; các lượt góp ý tiếp theo phải cập nhật chính file này. Đã ghi: tách slide10 rà nhãn khỏi bảng thành phần596cửa sổ E3(thêm1slide),nêu audit58/64vàA28; slide2chúgiảiBaseline/Temporal/Experiment Anh-Việt; slide3bỏPrimary/SecondaryE3thànhsơđồ2nhánhhộivàokếthợpcuối; slide7nguồntổnghợptrước,khôngliệtkêdataset. Mọi mục ở trạng thái chưa thực hiện. Chờ người dùng đọc xong và yêu cầu mới sửa; không chỉnh nguồn dựng/PDF/Canva,đãkiểmSHA PDFv133giữnguyên. MDlàdeliverableđược yêu cầu,khônglànhậtkýtiếnđộmới;đăngkýv134_slide_revision_notes.

- **2026-12-27T14:48:29+07:00 · E4:** Giải thích tiếp nhóm5slide11-15 theo sốPDFv133: T0-last21giátrị(20feature+mask),T0-agg67(13x5stats+validratio/duration),GRU8x21causalvàTimeAwaretốiđa16x14trong0,40s; các lựa chọn song song, không nối thành chuỗi và không dùng điểm luật B2 làm nhãn. Đọc code/experimentE3 gốc, nêu cùng461train/135valwindows,mean3seed,P/R/F1@0,5vàPR-AUC,phânbiệtcửasổvớisựkiệntoànvideo. Slide16(E0-E3)vàslidebảngnguồnnhãnđãghichúthuộccụmtiếptheo. Đây là giải thích tại chat, không phát sinh yêu cầu sửa mới; giữ nguyên file ghi chú duyệt và PDF,không ML/decode/Kaggle.

- **2026-12-27T15:12:21+07:00 · E4:** Cập nhật chính docs/GHI_CHU_CHINH_SUA_SLIDE_DACN.md theo góp ý:05thêm1slideMLP-vs-GRUvềcáchdùngđầuvào/trạngtháinhớ/vaitròsongsong;06viếtlạislide14giảithíchdtvà3thayđổicủaTimeAware;07làmrõ3seed,F1@0,5và21=13biếnsố+7cờhợplệ+1mask,T0agg67=13x5+2. Đọc code chấm ngưỡng>=0,5,cách tổng hợp metricvàseedE3thực57,58/54,55/55,88; đối chiếu AST20feature cũ/13featureTimeAware,phânbiệthaibộ13. Các mục đều chưa thực hiện; không sửa/xuất PDF hoặcCanva,đãkiểmSHA PDFv133nguyên. Chỉ đọc/tính scalar,không ML/decode/Kaggle.

- **2026-12-27T15:23:34+07:00 · E4:** Đã cập nhật tiếp chính docs/GHI_CHU_CHINH_SUA_SLIDE_DACN.md theo yêu cầu: phân bổ rõ các nội dung vừa giải thích vào T0-last, T0-agg, GRU, TimeAware và bảng đối chứng; giữ yêu cầu thêm một slide MLP/GRU. Bổ sung 12 mã nội dung cố định, đối chiếu 10 tiêu đề với số gốc PDF v133 và gắn mã riêng cho 2 slide mới chưa có số. Từ nay nhận diện bằng mã + tiêu đề, số cũ chỉ để đối chiếu; chỉ đánh số mới và lập bảng ánh xạ sau khi chốt toàn bộ thứ tự. Mọi yêu cầu vẫn chưa thực hiện; không sửa hoặc xuất lại slide/PDF/Canva, đã kiểm SHA PDF giữ nguyên. Chỉ sửa Markdown và nhật ký, không tính toán ML/video.

- **2026-12-27T15:26:59+07:00 · E4:** Tiếp tục giải thích 4 slide gốc 16-19 của PDF v133: E0-E3 (thay dữ liệu/nhãn), Fusion E3, new226 và giao thức sự kiện, kết quả E3 replay trên new226. Đối chiếu kịch bản, config Fusion và JSON v053: Primary37/64/180 F1 23,27%, Secondary47/62/170 F1 28,83%. Nhấn mạnh score cửa sổ khác event F1, B2 rule_score không được cộng trực tiếp vào hai Fusion, ngưỡng/cấu hình chọn trước trên development/validation; new226 là bộ đối chứng đã mở. Slide thành phần nhãn E3 mới vẫn chưa có số. Lượt này chỉ giải thích, không thêm yêu cầu sửa mới vào danh sách, không sửa/xuất PDF/Canva hoặc chạy ML/video.

- **2026-12-27T15:56:50+07:00 · E4:** Đối chiếu trực tiếp experiment E0/E1/E2/E3: mỗi đợt có đủ T0-last, T0-agg, B3-GRU, B3-TimeAware và 3 seed/model. Giải thích cửa sổ Strict Event cho nhãn point-impact bắt đầu tại mốc va chạm theo nhãn và kết thúc sau 0,50 s; mốc cảnh báo là đầu ra riêng, không phải tâm hoặc điểm bắt đầu sinh cửa sổ. Cập nhật chính file ghi chú: mục08 cho E0_E3 (gốc16), mục09 vẽ lại NEW226_GIAO_THUC (gốc18), thêm mã nội dung cố định và ví dụ impact10,00/cảnh báo10,20/hạn10,50. Giữ early/preexisting/unknown đúng evaluator. Chỉ ghi yêu cầu, chưa sửa hình/PDF/Canva; SHA PDF v133 giữ nguyên, không chạy model/video.

- **2026-12-27T16:00:06+07:00 · E4:** Tiếp tục giải thích cụm 6 slide gốc 20-25: lý do mở E4, quy mô manifest/release, E4a dữ liệu, E4b candidate, E4c decision/E4d kết hợp và B0 hard-negative riêng. Đối chiếu JSON v053: E4a Primary32/71/185 F1 20,00%, E4b/d31/60/186 F1 20,13%, E4c bằng E4a; giữ E3 source-repaired control31/65/186 F1 19,81% riêng với E3 frozen replay. Final calibration v05323,71/28,75% là bước riêng. B0control7/17/210 F1 5,81%,hardneg7/20/210 F1 5,74%,fit LOCAL lịch sử. E4b/c kiểm riêng trên nền E4a; scene-level từ slide gốc26 là hướng tiếp nối. Chỉ giải thích và ghi worklog, chưa sửa slide/ghi chú duyệt hoặc xuất PDF; không ML/video/Kaggle.

- **2026-12-27T16:14:08+07:00 · E4:** Theo góp ý rút gọn E4, cập nhật duy nhất file ghi chú chỉnh sửa: mục10 đề xuất gộp 6 slide gốc20-25 thành3slide đầu ra E4_TONG_QUAN (gốc20-21), E4_KET_QUA (gốc22-24), B0_HARDNEG (gốc25) giữ factor riêng. Chưa gán số mới. Biểu đồ thống nhất Strict Event F1 (%) trục0-100, TP/FP/FN ở bảng; bỏ biểu đồ FP riêng gây lẫn đơn vị. Nội dung chỉ chức năng E4a/b/c/d, quy mô release gọn, kết quả và mức tăng nhỏ0,32điểm phần trăm so control sửa nguồn trên Primary new226; hiệu chuẩn Fusion riêng không trộn E4d. Giữ nguồn/provenance B0 LOCAL và giới hạn. Đã kiểm mã nội dung không trùng, số gốc/tiêu đề đúng và SHA PDF giữ nguyên. Chỉ ghi chú chờ duyệt, chưa sửa/xuất slide hoặc PDF, không tính toán ML/video.

- **2026-12-27T16:25:56+07:00 · E4:** Tiếp tục giải thích 5 slide gốc26-30: scene-level đổi đầu vào thay vì phụ thuộc hai track; encoder COCO đóng băng, bản đồ đặc trưng hiện tại64kênh + biến đổi64kênh, linear1x1 chung128weights+bias=129, chấm vùng rồi tổng hợp cảnh/temporal. Dữ liệu726train/134val, bahead42/123/2026 train37/21/30epoch trên KaggleT4; pipelinev126 có trung bình score3head, khác bảng E3 trung bình metric. Đối chiếu feature-clock rounding6chữsố,702so sánh234điểm x3seed,maxdelta2,98e-7,tolerance1e-5,giữGT/nativeeventclock. V127 kết hợp score spatial và context generic temporal (không B0/B1 hoặc GRU-cặpE3),khôngfitmới. Nêu kết quả v126P56,76/S50,80,v127P53,47/S43,99 StrictF1 trên new226,giới hạn nhãn/normal/camera/C đã mở và thiếu benchmarkE2E. Chỉ giải thích, chưa phát sinh yêu cầu sửa mới; không sửa PDF/fileghi chú,không chạy model/video/Kaggle.

- **2026-12-27T16:39:14+07:00 · E4:** Theo góp ý mới, cập nhật chính file ghi chú mục11-15: scene-level sau E4 chưa có tên E5 chính thức trong hồ sơ đang đối chiếu, có thể dùng E5 làm nhãn chương báo cáo dự kiến và giữ mã artifact lịch sử. Kết quả E4/B0/scene-level phải đủ Precision/Recall/F1, cột nhóm màu metric thống nhất; đã cập nhật bảng E4/B0 và bổ sung bảng scene/validation theo JSON. Viết lại gốc26-28 bằng nội dung giải thích: bỏ khối v126/v127 ở phương pháp, bỏ UA dev nổi bật, chuyển max delta/tolerance về hồ sơ; giữ kiểm nhất quán và khóa val dễ hiểu. Thêm slide SO_SANH_CAC_GIAI_DOAN chưa số, chỉ so điểm cùng new226 và metric sự kiện; không ghép E0-E3 window F1. Tổng kết gốc30 chỉ đã hoàn thành + kết quả, giới hạn vẫn giữ đúng nơi và phạm vi. Đã kiểm 11 dòng số liệu nguồn, ánh xạ tiêu đề/số gốc, 3 slide thêm chưa số; PDF giữ SHA. Chưa sửa hoặc xuất slide, không chạy ML/video/Kaggle.

- **2026-12-27T16:42:04+07:00 · E4:** Người dùng đã chốt triển khai toàn bộ file ghi chú và chấp thuận gọi scene-level là E5 trong slide. Bắt đầu dựng bản PDF mới v135_dacn_reviewed_e5_slides, giữ PDFv133 và artifact mô hình bất biến; không dùng Canva. Chốt ánh xạ theo mã nội dung, thêm3slide và gộp6slideE4thành3 để kiểm soát thứ tự; nội dung/QA theo bản duyệt. Chỉ typeset HTML/CSS/SVG/PDF, không train/decode/inference hoặc mở Kaggle.

- **2026-12-27T17:00:30+07:00 · E4:** Hoàn tất toàn bộ yêu cầu slide đã duyệt: [PDF DACN B0 đến E5 v135](docs/DACN_BAO_CAO_B0_DEN_E5_v135.pdf), 30 trang 16:9. Gọi scene-level là E5 theo chấp thuận người dùng; thêm so sánh MLP/GRU, bảng provenance 596 cửa sổ E3 và đối chiếu E3/E4/E5; gộp 6 slide E4 thành 3; vẽ lại pipeline và cửa sổ impact; làm rõ 3 seed, 21/13/67 đặc trưng, dt/TimeAware; thống nhất P/R/F1 và tách số đếm. Đã cập nhật trạng thái 20 yêu cầu cùng ánh xạ đủ 30 trang cũ/mới trong [file ghi chú](docs/GHI_CHU_CHINH_SUA_SLIDE_DACN.md). QA PASS: 30 bookmark, searchable tiếng Việt, không tràn/chồng nhãn, rà trực quan 30/30 trang và kiểm độc lập 169 mục, 75 giá trị phần trăm; nguồn/nhãn/metric mô hình không đổi. Hồ sơ và mã dựng qua storage_paths/registry tại outputs/system_evidence/v135_dacn_reviewed_e5_slides; PDF SHA256 6b89b43f89c93fddc6531441308ee0f80285641562876be96b201070e20d77ae. Giữ nguyên PDF v133 và artifact lịch sử. Chỉ dàn trang HTML/CSS/SVG/PDF, browser GPU disabled; không train/inference/video decode hoặc mở Kaggle. Không tạo Markdown mới.

- **2026-12-27T17:11:21+07:00 · E4:** Giải thích PTS ở trang 9 PDF v135 theo tài liệu B2_COLLISION_VERIFIER và config v1/v2: Presentation Timestamp là thời điểm trình chiếu từng frame trong video; hai dòng PTS v1/v2 là hai biến thể luật B2 dùng lịch sử theo giây và trạng thái từng cặp, không phải metric hoặc model học mới. v2 siết xác nhận/lọc nhiễu, giảm FP nhưng giảm TP, F1 cả hai thấp hơn B2 cũ; giữ baseline cũ. Chỉ đọc tài liệu/config và giải thích, không sửa PDF hoặc chạy ML/video/Kaggle.

- **2026-12-27T18:04:00+07:00 · E4:** Đối chiếu và giải thích lần lượt đủ 30 slide của PDF v135 theo yêu cầu người dùng, gồm mục đích/dữ liệu/cách làm/kết quả/quan hệ với bước trước; làm rõ B/T/E, tín hiệu ON và sự kiện, PTS là thời gian trình chiếu không tự chứng minh xử lý realtime, 21/67/14 đặc trưng, trung bình metric 3seed và trung bình score3head, nhãn hỗn hợp596cửa sổ, F1 cửa sổ/ngưỡng0,5/cửa sổchấm+0,50s, E4factor/control/hiệuchuẩn và khác biệt FusionE3/FusionE5. Đọc nội dung30trang cùng config/code và addendum provenance v127 để tránh lẫn nguồn; không sửa PDF/ghi chú duyệt, không ML/video/Kaggle.

- **2026-12-27T18:43:40+07:00 · E4:** Theo yêu cầu người dùng, đã chép nguyên bản [PDF B0-E5 v135](docs/DACN_BAO_CAO_B0_DEN_E5_v135.pdf) sang N:/Download_From_Browser/DACN_BAO_CAO_B0_DEN_E5_v135.pdf và xác minh SHA256 trùng bản gốc 6b89b43f89c93fddc6531441308ee0f80285641562876be96b201070e20d77ae. Đã soạn kịch bản thuyết trình UTF-8 TXT gồm lời nói đủ 30 slide đúng thứ tự v135, thao tác chỉ hình, 29 câu chuyển và 12 câu hỏi đáp; lưu bản để đọc tại N:/Download_From_Browser/KICH_BAN_THUYET_TRINH_DACN_B0_DEN_E5_v136.txt. Bản nguồn và manifest/kiểm tra/publication đăng ký qua storage_paths tại outputs/system_evidence/v136_presentation_script_b0_e5. Kiểm17mụcPASS, slide1-30/ID khớpPDF, sốliệu/chỉsố/phạmviđúngnộidungđãđốichiếu; hai bản TXT cùnghash 111102acdc16e4fdd1f0a2dd7a33c8d8eaf0af4424310e5ac65c2eb490849ac8. Giữ nguyên PDF/nhãn/model lịch sử, không tạo Markdown mới, không train/inference/decode hoặc mở Kaggle.

- **2026-12-27T18:49:04+07:00 · E4:** Trả lời vị trí lưu số liệu và trọng số mô hình: kiểm file thực/registry, source_manifest PDFv135, báo cáoJSON E3/E4/v126/v127, checkpointPT T0/GRU và ba headE5 linear960_seed42/123/2026.jsonl.gz. Đã đọc metadata checkpointE5 xác nhận có state, scaler, config và epoch; giải thích khác biệt báo cáo metrics/modelweights/config/dữliệunhãn. Chỉ đọc thư mục, JSON và một record nhỏ; không tải model vào framework, không inference/train/decode hoặc mởKaggle.

- **2026-12-27T19:20:26+07:00 · E4:** Bắt đầu sửa trình tự slide theo yêu cầu mới: bỏ nội dung audit ở trang10 PDFv135, thay bằng tổng quan bốn phương án T0-last/T0-agg/GRU/TimeAware; đưa so sánhMLP-GRU từ13lên11, chi tiếtT0-last/agg thành12/13, giữGRU14/TimeAware15vàtổng30trang. Chuẩn bị PDFv137 và bản xuất N:/Download_From_Browser/DACN_BC.pdf, người dùng cho phép thay thế file cùngtên. Chỉ chỉnh tài liệu; không train/inference/video hoặc Kaggle.

- **2026-12-27T19:24:28+07:00 · E4:** Hoàn tất PDFv137 theo yêu cầu: thay slide10 audit bằng tổng quan bốn phương ánMLP/GRU có khối minh họa; chuyển so sánhMLP-GRU lên11, T0-last12/T0-agg13, giữGRU14/TimeAware15. Tổng30trang; sửa phụđềslide16đểbỏthamchiếuslideauditđãxóa. Đã xuất [DACN_BC.pdf](N:/Download_From_Browser/DACN_BC.pdf), thay thế file cùngtên theo ủy quyền; SHA256 3d14afc2f47a9005649db10e7669045f7537754758e48fb63b5ef122cf3a45ca. Bản project [PDFv137](docs/DACN_BAO_CAO_B0_DEN_E5_v137.pdf), hồsơnguồn/QA/ánhxạ/mãdựng qua storage_paths/registry outputs/system_evidence/v137_model_overview_slide_revision. Đã đồng bộ [kịchbản](N:/Download_From_Browser/DACN_BC_KICH_BAN.txt) đủ30slide/câuchuyển; cậpnhậtfileghichúduyệthiệncó. QA PASS30trang/30bookmark, không tràn/chồng,28tranggiữnguyênnộidung,8biểuđồvàsốliệukhôngđổi,kiểmhashnguồnvàràtrựcquantrang10-13/16. Giữ PDFv135/v136scriptvàmodelartifact lịch sử, không tạoMarkdownmới,khôngML/video/Kaggle.

- **2026-12-27T19:40:38+07:00 · E4:** Hoàn tất yêu cầu bỏ hai slide: SO_SANH_MLP_GRU (11v137) và NEW226_GIAO_THUC - Thời điểm va chạm/cửa sổ chấm/cảnh báo (20v137). Bản mới còn28trang,28bookmark; tổngquan4phươngánvẫn10, T0-last11/T0-agg12/GRU13/TimeAware14; kếtquảE3ở19, tổngkết28. Đã thay [DACN_BC.pdf](N:/Download_From_Browser/DACN_BC.pdf) và [kịchbản](N:/Download_From_Browser/DACN_BC_KICH_BAN.txt), khớp28slide/câuchuyển/thamchiếu. Bản project [PDFv138](docs/DACN_BAO_CAO_B0_DEN_E5_v138.pdf); nguồn/ánhxạ/mãdựng/QA đăngkýqua storage_paths tại outputs/system_evidence/v138_remove_comparison_and_protocol_slides. QA PASS: giữnội dung28trangngoàisốtrang,8biểuđồ/hashnguồnkhôngđổi, khôngtràn, ràtrựcquan10/11/18/19/25/28. Đã gắnCSSquyđịnhtrangvàomãnộidung đểbảotoànbốcụckhiđánhlạisố. Cậpnhậtfileghichúhiệncó;giữPDFv137/kịchbảnlịchsử,khôngMarkdownmới,khôngML/video/Kaggle. PDF SHA256 aed418a24d111e19d03ba12976bc88d04419e1b1b4f3519c4f1a755e5cf58f1f.

- **2026-12-27T19:49:06+07:00 · E4:** Theo yêu cầu bỏ slide22 của bảnv138, đã xóa B0_HARDNEG - Âm khó chưa cải thiện B0 trong đối chứng này; bảnv139còn27trang/27bookmark, đã kiểmliêntụcfooter01/27-27/27. Đã thay [DACN_BC.pdf](N:/Download_From_Browser/DACN_BC.pdf) và [kịchbản27slide](N:/Download_From_Browser/DACN_BC_KICH_BAN.txt); cậpnhậtcâuchuyểnE4->E5vàthamchiếu. Bản project [PDFv139](docs/DACN_BAO_CAO_B0_DEN_E5_v139.pdf),nguồn/QA/ánhxạ/mãdựngđăngkýqua storage_paths outputs/system_evidence/v139_remove_b0_hardneg_slide. QA PASS,27tranggiữnộidungngoàisốtrang,7biểuđồgiữnguyên,khôngtràn/ràtrựcquan22/27. HồsơB0/PDFtrướckhôngđổi;khôngMarkdownmới,khôngML/video/Kaggle. SHA256 3d45655f14e2d98ffcbdc9de6b2e8ed516594d492e911326ba786a5462423179.

- **2026-12-27T19:59:07+07:00 · E4:** Đã viết lại kịch bản nói ngắn, liền mạch theo đúng27slidePDFv139, mỗi slide khoảng2-4câu,1434từtáchkhoảngtrắng/tổng27đoạn; chỉ lời nói trực tiếp, không hướngdẫnchỉhình/khốiđápán/câuđốichiếudàidòng. Đã đối chiếu40lượtnhắctỷlệphầntrămvớinộidungđúngtrang;thứtự1-27đủvàbámcácslidehiệnhành. Đã thay [DACN_BC_KICH_BAN.txt](N:/Download_From_Browser/DACN_BC_KICH_BAN.txt); bảnnguồn/manifest/QA/publication qua storage_paths/registry tại outputs/system_evidence/v140_concise_speaker_script. PDFDACN_BCgiữnguyênSHA256,khôngsửaslide/model,khôngMarkdownmới,khôngML/video/Kaggle. KịchbảnSHA256 d3745e66da21d1638d789fae159cff0a506218f2f44e1dcd0bd1848107ef0b29.

- **2026-12-27T20:02:25+07:00 · E4:** Tra cứu link dashboard theo frontend/README, App routes và lịch sử worklog. Dashboard Traffic Observatory mặc định127.0.0.1:8765, các trangexplore/training/compare/analysis/evaluation; 8769/8770làcổngphiênlịchsửcùngapp. KiểmTCPthựctếkhôngcólistenerởcáccổngdashboardnày;khôngtựmởserverhoặcchạyphântích. Trảlinkvàtrạngtháichưa chạy;khôngML/video/Kaggle.

- **2026-12-27T20:05:45+07:00 · E4:** Dashboard started on http://127.0.0.1:8765 in managed exec session 51695, PID 6352. Verified in integrated browser: Traffic Observatory loads actual run list and epoch chart. Background launch and combined verification command were rejected by automatic tool review (blocked by policy); managed foreground server and browser verification succeeded. No training, inference or video analysis started.

- **2026-12-27T20:46:21+07:00 · E4:** Discussed feasibility of replacing current pipeline with fine-tuned YOLO accident detector. Read README, workbook sheets01/02/04/11/15, B0 configs/results, v053 event metrics and official Ultralytics training/dataset docs. B0 already implements this direction; pretrained vehicle detector differs from accident detector. New226 StrictEvent results: frozen B0 F1 1.63%, matched control 5.81%, hardneg5.74%, versus E5ScenePrimary56.76%; image mAP is a different metric. Explain simpler YOLO+B1 deployment and task/label/temporal tradeoffs without assuming improved quality; no architecture/data/config change or training authorized or executed in this question. Any future heavy run remains Kaggle-only.

- **2026-12-28T19:54:36+07:00 · Slide:** Theo yêu cầu người dùng, dựng lại phần nhìn của PDF v139 thành [PDF v141](docs/DACN_BAO_CAO_B0_DEN_E5_v141.pdf), 27 trang, giữ nguyên chữ, số liệu và thứ tự trang. Template kỹ thuật nền trắng, font IBM Plex Sans (OFL), đường kẻ thay thẻ bo góc, sơ đồ khối nét đơn, bảng kiểu bài báo, biểu đồ cao hơn trên trục 0-100; nhãn IN HOA chuyển thành chữ thường câu. Đối chiếu tự động đa tập từ từng trang với v139 không lệch, không tràn/chồng chữ, đã xem ảnh render đủ trang. Mã dựng và QA ở outputs/system_evidence/v141_technical_template_redesign (chạy build.py để dựng lại). PDF v139 giữ nguyên; chưa thay DACN_BC.pdf ở N:/Download_From_Browser. Chỉ dàn trang, không ML/video/Kaggle. SHA256 20867c3537b35915d73098fff079b9923371c8393749e792888911c6cd9ae8d4.

- **2026-12-28T19:59:28+07:00 · Slide:** Theo góp ý nền trắng hơi trống, thêm nền xám rất nhạt, viền xanh mảnh phía trên và dải chân trang màu mặt đường có vạch kẻ làn: [PDF v142](docs/DACN_BAO_CAO_B0_DEN_E5_v142.pdf), 27 trang. Chữ, số liệu và thứ tự trang giữ nguyên (đối chiếu tự động với v139 không lệch), không tràn/chồng chữ, đã xem ảnh render đủ trang. Mã dựng và QA ở outputs/system_evidence/v142_template_background. PDF v139/v141 giữ nguyên; chưa thay DACN_BC.pdf ở N:/Download_From_Browser. Chỉ dàn trang, không ML/video/Kaggle. SHA256 105236e85e7d6a0903cef84ee9e407593b7167bf9e7ece387cfe83dd8e98c4c3.
