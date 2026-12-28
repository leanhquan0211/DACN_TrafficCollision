import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SLIDEV_DIR = ROOT / "dacn-slidev-presentation"
METRICS_PATH = SLIDEV_DIR / "data" / "slides_metrics.json"
IMG_DIR = SLIDEV_DIR / "assets" / "images"
OUT_HTML = Path(__file__).resolve().parent / "slides_b0_e3.html"

metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))


def img_uri(name: str) -> str:
    return (IMG_DIR / name).resolve().as_uri()


def bar_row(label: str, val: float, max_val: float, color: str, suffix: str = "%", bold: bool = False) -> str:
    pct = min(100.0, max(0.0, (val / max_val) * 100.0))
    val_str = f"{val:.2f}".replace(".", ",") if isinstance(val, float) else str(val)
    if suffix == " đoạn" or suffix == " w" or suffix == " FP":
        val_str = f"{int(val):,}".replace(",", ".")
    weight = "font-weight:700; color:#1D1B1A;" if bold else "color:#3E3834;"
    return f"""
    <div class="bar-item">
      <div class="bar-label" style="{weight}">{label}</div>
      <div class="bar-track">
        <div class="bar-fill" style="width:{pct:.1f}%; background:{color};"></div>
      </div>
      <div class="bar-val">{val_str}{suffix}</div>
    </div>
    """


def slide_shell(
    page_no: int,
    section: str,
    title: str,
    subtitle: str,
    body_html: str,
    source: str,
    callout: str = "",
) -> str:
    callout_html = f'<div class="callout">{callout}</div>' if callout else ""
    header_html = (
        f"""
        <div class="title-block">
          <h1>{title}</h1>
          <div class="subtitle">{subtitle}</div>
        </div>
        """
        if page_no > 1
        else ""
    )
    return f"""
    <section class="slide">
      <div class="top-bar">
        <div class="brand">
          <span class="pill"></span>
          <span>DACN_TRAFFICCOLLISION</span>
        </div>
        <div class="section-tag">{section}</div>
      </div>
      {header_html}
      <div class="content">
        {body_html}
      </div>
      {callout_html}
      <div class="footer">
        <span>{source}</span>
        <span class="page-num">{page_no:02d} / 15</span>
      </div>
    </section>
    """


slides = []

# 01 - Cover
slides.append(
    slide_shell(
        1,
        "GIỚI THIỆU",
        "",
        "",
        f"""
        <div class="cover-grid">
          <div class="cover-left">
            <h1 class="cover-title">
              Phát hiện và cảnh báo<br/>
              <span class="accent">va chạm giao thông</span><br/>
              từ video CCTV
            </h1>
            <p class="cover-sub">
              Kết hợp nhận diện vùng va chạm theo khung hình (B0/B1), theo dõi cặp phương tiện (B2) và học chuỗi thời gian nhân quả (T0/B3).
            </p>
            <div class="cover-meta">
              <div><strong>Phạm vi:</strong> Va chạm ô tô – ô tô trên camera CCTV</div>
              <div><strong>Lộ trình:</strong> B0 → B1 → B2 → T0/B3 (E0–E3)</div>
              <div><strong>Đánh giá khóa:</strong> 408 video · 9 cấu hình</div>
            </div>
          </div>
          <div class="cover-right">
            <div class="img-card">
              <img src="{img_uri('accident_sample.png')}" alt="Khung hình va chạm thực tế" />
              <div class="img-caption">ACCIDENT · Khung hình va chạm thực tế (Hệ thống B0–E3)</div>
            </div>
          </div>
        </div>
        """,
        "Nguồn: docs/BAO_CAO_TIEN_DO_DACN.md · assets/images/accident_sample.png",
    )
)

# 02 - Problem & RQ1/RQ2
slides.append(
    slide_shell(
        2,
        "TỔNG QUAN ĐỀ TÀI",
        "Bài toán cảnh báo nhân quả &amp; Câu hỏi nghiên cứu",
        "Vì sao nhận diện ảnh đơn lẻ chưa đủ cho hệ thống cảnh báo va chạm giao thông?",
        """
        <div class="grid-3" style="flex:1;">
          <div class="card accent-coral" style="justify-content:space-between;">
            <div>
              <div class="card-kicker coral">1 · MƠ HỒ NGOẠI HÌNH</div>
              <div class="card-h">B0 đơn khung hình dễ báo giả</div>
            </div>
            <p class="card-p">Detector tĩnh dễ nhầm mật độ xe dày, bóng đổ hoặc xe dừng đèn đỏ thành va chạm (<strong>94,74%</strong> video-level FA trên negative Cohort C).</p>
          </div>
          <div class="card accent-teal" style="justify-content:space-between;">
            <div>
              <div class="card-kicker teal">2 · GẦN NHAU ≠ VA CHẠM</div>
              <div class="card-h">Góc chiếu phối cảnh 2D gây nhiễu</div>
            </div>
            <p class="card-p">Chồng lấn bounding-box trên mặt phẳng ảnh thường xảy ra ở ngã tư đông hoặc cao tốc dù hai xe không va chạm vật lý.</p>
          </div>
          <div class="card accent-green" style="justify-content:space-between;">
            <div>
              <div class="card-kicker green">3 · RÀNG BUỘC NHÂN QUẢ</div>
              <div class="card-h">Định vị tức thời [+0,50 s]</div>
            </div>
            <p class="card-p">Hệ thống chỉ dùng khung hình quá khứ/hiện tại và cảnh báo phải rơi đúng cửa sổ <code>[t_impact, t_impact + 0,50 s]</code>.</p>
          </div>
        </div>
        <div class="grid-2" style="flex:0.85;">
          <div class="card accent-blue">
            <div class="card-kicker blue">RQ1 · ĐỘ CHÍNH XÁC &amp; GIẢM BÁO ĐỘNG GIẢ</div>
            <p class="card-p" style="margin-top:8px;">Học chuỗi thời gian và diễn tiến quỹ đạo theo cặp xe có giảm báo động giả trên cảnh khó mà vẫn giữ recall tương đương so với B0/B1 đơn thuần không?</p>
          </div>
          <div class="card accent-brown">
            <div class="card-kicker brown">RQ2 · CHI PHÍ TÍNH TOÁN &amp; THỜI GIAN THỰC</div>
            <p class="card-p" style="margin-top:8px;">Mức cải thiện có tương xứng với chi phí FPS, độ trễ và VRAM trên GPU laptop phổ thông (RTX 3050 Ti) khi chạy pipeline hợp nhất không?</p>
          </div>
        </div>
        """,
        "Nguồn: docs/BAO_CAO_TIEN_DO_DACN.md · v033/v034 Cohort C.",
        "Mục tiêu cốt lõi: giảm báo giả trên giao thông bình thường mà không đánh mất khả năng định vị đúng thời điểm va chạm.",
    )
)

# 03 - Architecture
slides.append(
    slide_shell(
        3,
        "KIẾN TRÚC HỆ THỐNG",
        "Kiến trúc hai nhánh song song &amp; Hai đường Fusion độc lập",
        "Tách biệt nhánh Ngoại hình (B0/B1) và nhánh Chuyển động (B2/T0/B3) trước khi hợp nhất và đánh giá.",
        """
        <div class="arch-wrap">
          <div class="arch-col" style="width:17%;">
            <div class="arch-node dark">
              <div class="node-tag">ĐẦU VÀO</div>
              <div class="node-title">Video CCTV</div>
              <div class="node-sub">Luồng khung hình nhân quả theo thời gian</div>
            </div>
          </div>
          <div class="arch-arrow">→</div>
          <div class="arch-col" style="width:36%; gap:12px;">
            <div class="arch-node blue">
              <div class="node-tag blue">NHÁNH NGOẠI HÌNH</div>
              <div class="node-title">B0 (YOLOv8s) → B1 (3-of-5 / EMA)</div>
              <div class="node-sub">Phát hiện vùng va chạm @ 960×960 &amp; lọc chớp giả</div>
            </div>
            <div class="arch-node teal">
              <div class="node-tag teal">NHÁNH CHUYỂN ĐỘNG</div>
              <div class="node-title">B2 (ByteTrack) → T0 / B3</div>
              <div class="node-sub">Theo dõi cặp xe, trích đặc trưng &amp; học chuỗi thời gian</div>
            </div>
          </div>
          <div class="arch-arrow">→</div>
          <div class="arch-col" style="width:24%; gap:12px;">
            <div class="arch-node blue">
              <div class="node-tag blue">PRIMARY FUSION</div>
              <div class="node-title">F0_AND (B1 ∧ B3_GRU)</div>
              <div class="node-sub">Ngưỡng B3 ≥ 0,60</div>
            </div>
            <div class="arch-node teal">
              <div class="node-tag teal">SECONDARY FUSION</div>
              <div class="node-title">F3_OOF Logistic</div>
              <div class="node-sub">T0-last, ngưỡng ≥ 0,70</div>
            </div>
          </div>
          <div class="arch-arrow">→</div>
          <div class="arch-col" style="width:17%;">
            <div class="arch-node coral">
              <div class="node-tag coral">ĐÁNH GIÁ</div>
              <div class="node-title">Strict [+0,50 s]</div>
              <div class="node-sub">Và Video-level trên 408 video</div>
            </div>
          </div>
        </div>
        <div class="grid-3" style="margin-top:14px;">
          <div class="card"><div class="card-p"><strong>Song song, không nối tiếp:</strong> B0/B1 và B2/T0/B3 chạy độc lập từ khung hình đầu vào.</div></div>
          <div class="card"><div class="card-p"><strong>Hai cơ chế hợp nhất:</strong> Cổng logic cứng (<code>F0_AND</code>) và hồi quy hiệu chuẩn (<code>F3_OOF</code>).</div></div>
          <div class="card"><div class="card-p"><strong>Tính nhân quả:</strong> Mọi tầng chỉ sử dụng thông tin đến thời điểm <code>t</code>.</div></div>
        </div>
        """,
        "Nguồn: src/pipeline/ · configs/fusion_calibration/ · Chỉ mô tả pipeline B0–E3.",
    )
)

# 04 - Datasets & Isolation
slides.append(
    slide_shell(
        4,
        "DỮ LIỆU &amp; TÁCH NGUỒN",
        "Dữ liệu công khai, cách ly v009 &amp; Bộ đánh giá 408 video",
        "Khóa tách nguồn theo source_group nhằm ngăn rò rỉ camera giữa train, validation và tập kiểm thử độc lập.",
        """
        <div class="grid-2">
          <div class="card">
            <div class="card-kicker">4 NGUỒN DỮ LIỆU CÔNG KHAI</div>
            <ul class="clean-list" style="margin-top:8px;">
              <li><strong style="color:#1E8E5A;">ACCIDENT:</strong> Video va chạm CCTV thực tế (nhãn dương).</li>
              <li><strong style="color:#1E8E5A;">TAD:</strong> Cao tốc gồm cả clip va chạm và giao thông bình thường.</li>
              <li><strong style="color:#6B7280;">UA-DETRAC:</strong> Camera giao thông đông xe bình thường (âm khó).</li>
              <li><strong style="color:#1D5FD6;">CADP (001407):</strong> Chuỗi đối chứng ground-truth tham chiếu.</li>
            </ul>
            <div class="sub-box">
              <strong>Cách ly v009:</strong> Loại bỏ camera trùng lặp và tách tuyệt đối theo <code>source_group</code> trước khi huấn luyện và đánh giá.
            </div>
          </div>
          <div class="card">
            <div class="card-kicker">PHÂN BỐ TẬP ĐÁNH GIÁ CUỐI v033 (408 VIDEO DUY NHẤT)</div>
            <div style="margin-top:10px; display:flex; flex-direction:column; gap:12px;">
              <div>
                <div class="split-head"><span>Development E3 (Hiệu chuẩn Fusion)</span><strong>75 video (56 Dương · 19 Âm)</strong></div>
                <div class="split-bar"><div style="width:74.7%; background:#1E8E5A;"></div><div style="width:25.3%; background:#6B7280;"></div></div>
              </div>
              <div>
                <div class="split-head"><span>Extended Cohort B (Tổng hợp mở rộng)</span><strong>344 video</strong></div>
                <div class="split-bar"><div style="width:84.3%; background:#1D5FD6;"></div></div>
              </div>
              <div>
                <div class="split-head"><span>Independent Cohort C (0% trùng nguồn train)</span><strong>102 video (26 Dương · 76 Âm)</strong></div>
                <div class="split-bar"><div style="width:25.5%; background:#1E8E5A;"></div><div style="width:74.5%; background:#6B7280;"></div></div>
              </div>
            </div>
            <div class="legend-row" style="margin-top:12px;">
              <span><i class="dot" style="background:#1E8E5A;"></i>Clip va chạm (Positive)</span>
              <span><i class="dot" style="background:#6B7280;"></i>Giao thông bình thường (Negative)</span>
            </div>
          </div>
        </div>
        """,
        "Nguồn: final_eval_aggregated_v033.json · v025_e3_event_calibration_fusion · Quy ước màu: xám trung tính = negative.",
        "Cohort C có tỷ lệ negative cao (76/102 video) từ nguồn camera độc lập, phản ánh sát thực tế giám sát giao thông.",
    )
)

# 05 - B0 YOLOv8
b0_bars = "".join(
    bar_row(f"{r['run']} · mAP50", r["map50"], 80.0, "#E65D36" if r["run"] == "V12" else "#8C6D53")
    + bar_row(f"{r['run']} · mAP50–95", r["map50_95"], 80.0, "#23201E")
    for r in metrics["b0_kaggle_runs"]
)
slides.append(
    slide_shell(
        5,
        "PHƯƠNG PHÁP · B0",
        "B0 — Phát hiện vùng va chạm theo từng frame (YOLOv8s)",
        "Huấn luyện trên Kaggle (2.681 train / 307 val) ở độ phân giải 960×960 FP32 để bắt vùng tai nạn nhỏ.",
        f"""
        <div class="grid-12">
          <div class="col-7 card">
            <div class="card-kicker">SO SÁNH CÁC RUN B0 TRÊN CÙNG TẬP 307 ẢNH VALIDATION</div>
            <div class="bars-box" style="margin-top:8px;">
              {b0_bars}
            </div>
            <div class="sub-box">
              <strong>Lưu ý tách split:</strong> Run local <code>b0_s960_v1</code> đạt 68,60% mAP50 trên tập 217 ảnh val khác nên không gộp vào biểu đồ V9–V12.
            </div>
          </div>
          <div class="col-5 img-card" style="display:flex; flex-direction:column;">
            <img src="{img_uri('b0_val_sample.jpg')}" alt="Ảnh dự đoán validation B0" style="height:365px;" />
            <div class="img-caption">B0 V12 (70,63% mAP50 · 56,10% mAP50–95) · conf ≥ 0,27</div>
          </div>
        </div>
        """,
        "Nguồn: docs/BAO_CAO_TIEN_DO_DACN.md · slides_metrics.json (b0_kaggle_runs).",
    )
)

# 06 - B1 & B2
b1_bars = "".join(
    bar_row(r["method"], r["segments"], 35.0, "#E65D36" if "B0" in r["method"] else "#1E8E5A", " đoạn")
    for r in metrics["b1_on_segments"]
)
slides.append(
    slide_shell(
        6,
        "PHƯƠNG PHÁP · B1 &amp; B2",
        "B1 Lọc thời gian &amp; B2 Theo dõi cặp phương tiện (ByteTrack)",
        "Giảm nhiễu chớp tín hiệu đơn khung hình ở B1 và trích xuất cặp phương tiện tương tác ở B2.",
        f"""
        <div class="grid-12">
          <div class="col-6" style="display:flex; flex-direction:column; gap:12px;">
            <div class="card">
              <div class="card-kicker">B1 · GIẢM ĐOẠN ON GIẢ TRÊN 1.296 FRAME ÂM</div>
              <div class="bars-box" style="margin-top:8px;">
                {b1_bars}
              </div>
            </div>
            <div class="card accent-teal">
              <div class="card-kicker teal">B2 · THEO DÕI &amp; LUẬT CHUYỂN ĐỘNG</div>
              <ul class="clean-list" style="margin-top:6px;">
                <li><strong>Tracker:</strong> YOLOv8n @ 640×640 + ByteTrack (<code>persist=True</code>).</li>
                <li><strong>Cặp phương tiện:</strong> Tính khoảng cách, tốc độ tiếp cận, IoU và đổi hướng đột ngột để phát hiện ứng viên va chạm.</li>
              </ul>
            </div>
          </div>
          <div class="col-6 img-card" style="display:flex; flex-direction:column;">
            <img src="{img_uri('pair_spot_check.jpg')}" alt="Kiểm tra ghép cặp phương tiện B2" style="height:355px; object-fit:contain; background:#141414;" />
            <div class="img-caption">Minh họa ghép cặp phương tiện và kiểm tra trạng thái quỹ đạo B2</div>
          </div>
        </div>
        """,
        "Nguồn: slides_metrics.json (b1_on_segments) · assets/images/pair_spot_check.jpg.",
    )
)

# 07 - T0 & B3
slides.append(
    slide_shell(
        7,
        "PHƯƠNG PHÁP · T0 &amp; B3",
        "T0 (MLP) &amp; B3 (GRU / TimeAware) học chuyển động cặp xe",
        "Đối chiếu mô hình không có bộ nhớ tuần tự (T0) với mạng hồi tiếp nhân quả theo thời gian (B3).",
        """
        <div class="grid-2">
          <div class="card accent-gray">
            <div class="card-head-row">
              <span class="card-kicker">T0 · BASELINE MLP (KHÔNG HỒI QUY)</span>
              <span class="badge-pill">Hidden: 32</span>
            </div>
            <ul class="clean-list" style="margin-top:10px;">
              <li><strong>T0-last (<code>21 chiều</code>):</strong> Chỉ nhận vector đặc trưng tại khung hình cuối cùng của cửa sổ.</li>
              <li><strong>T0-agg (<code>67 chiều</code>):</strong> Tổng hợp thống kê (mean/max/min/std) trên cửa sổ trượt, bỏ qua thứ tự từng bước.</li>
            </ul>
            <div class="sub-box">Vai trò đối chứng: kiểm tra xem thống kê tĩnh hay khung cuối có đủ thay thế chuỗi tuần tự hay không.</div>
          </div>
          <div class="card accent-teal">
            <div class="card-head-row">
              <span class="card-kicker teal">B3 · MẠNG HỒI TIẾP NHÂN QUẢ (GRU)</span>
              <span class="badge-pill">Hidden: 96</span>
            </div>
            <ul class="clean-list" style="margin-top:10px;">
              <li><strong>B3-GRU (<code>8 × 21</code>):</strong> Đọc tuần tự 8 khung hình liên tiếp của 21 đặc trưng cặp xe theo đúng chiều thời gian.</li>
              <li><strong>B3-TimeAware (<code>16 × 14</code>):</strong> Chuẩn hóa theo bước thời gian thực <code>dt_s</code> và reset trạng thái ẩn khi mất track.</li>
            </ul>
            <div class="sub-box">Vai trò: nắm bắt diễn tiến hội tụ → tiếp xúc → giảm tốc bất thường theo thời gian thực.</div>
          </div>
        </div>
        """,
        "Nguồn: Kiểm tra kích thước tensor thực tế từ checkpoint (t0_last_best.pt, t0_agg_best.pt, b3_gru_best.pt, b3_gru_time_aware_best.pt).",
        "Kiến trúc giữ nguyên tính nhân quả: tại thời điểm t chỉ đọc các bước ≤ t, không nhìn trước khung hình tương lai.",
    )
)

# 08 - E0-E3 & Ablation
e_bars = "".join(
    bar_row(f"{r['exp']} · Train", r["train"], 500.0, "#1D5FD6", " w")
    + bar_row(f"{r['exp']} · Val", r["val"], 500.0, "#0D9488", " w")
    for r in metrics["e0_e3_windows"]
)
ab_bars = "".join(
    bar_row(f"{r['model']} · Đúng thứ tự", r["ordered"], 90.0, "#1E8E5A")
    + bar_row(f"{r['model']} · Xáo trộn", r["shuffled"], 90.0, "#E65D36")
    for r in metrics["ablation_pr_auc"]
)
slides.append(
    slide_shell(
        8,
        "MỞ RỘNG &amp; ABLATION",
        "Mở rộng dữ liệu E0 → E3 &amp; Chứng minh vai trò thứ tự thời gian",
        "Tăng quy mô cửa sổ cặp xe thêm 44% và kiểm chứng tác động của thứ tự thời gian trên 3 seed.",
        f"""
        <div class="grid-2">
          <div class="card">
            <div class="card-kicker">MỞ RỘNG CỬA SỔ HUẤN LUYỆN / VAL (E0 → E3)</div>
            <div class="bars-box" style="margin-top:8px;">
              {e_bars}
            </div>
            <div class="sub-box">Tổng số cửa sổ tăng từ <strong>414 (E0)</strong> lên <strong>596 (E3)</strong> với khóa tách nguồn <code>v009</code>.</div>
          </div>
          <div class="card">
            <div class="card-kicker">ABLATION HOÁN VỊ THỨ TỰ (PR-AUC VALIDATION, 3 SEED)</div>
            <div class="bars-box" style="margin-top:8px;">
              {ab_bars}
            </div>
            <div class="sub-box">Xáo trộn thứ tự làm PR-AUC giảm <strong>−4,04 đpt</strong> ở B3-GRU (<code>78,27% → 74,23%</code>) và <strong>−7,47 đpt</strong> ở B3-TimeAware (<code>76,73% → 69,26%</code>).</div>
          </div>
        </div>
        """,
        "Nguồn: slides_metrics.json (e0_e3_windows, ablation_pr_auc) · v024_phase1_and_temporal_ablation.",
    )
)

# 09 - Eval Protocol
slides.append(
    slide_shell(
        9,
        "GIAO THỨC ĐÁNH GIÁ",
        "Giao thức đánh giá Strict [+0,50 s] so với Video-level",
        "Phân biệt đánh giá định vị thời điểm nổ cảnh báo tức thời với đánh giá mức độ phát hiện theo clip.",
        """
        <div class="card" style="padding:16px 20px;">
          <div class="card-kicker">CỬA SỔ KHỚP SỰ KIỆN STRICT NHÂN QUẢ (CAUSAL ONSET MATCHING)</div>
          <div class="timeline-bar">
            <div class="tl-seg early">Sớm (&lt; t_impact) → FP</div>
            <div class="tl-seg strict">Cửa sổ Strict [t_impact, +0,50 s] → Cảnh báo đầu = TP</div>
            <div class="tl-seg late">Trễ (&gt; +0,50 s) → FP</div>
          </div>
          <div class="tl-note">Cảnh báo đầu tiên rơi vào cửa sổ xanh được tính 1 TP; cảnh báo lặp lại hoặc ngoài cửa sổ tính là FP.</div>
        </div>
        <div class="grid-3" style="margin-top:14px;">
          <div class="card accent-green">
            <div class="card-kicker green">STRICT EVENT METRIC</div>
            <p class="card-p" style="margin-top:6px;">Đo độ chính xác định vị thời điểm phát sinh va chạm trong <code>+0,50 s</code> thông qua Precision, Recall và Strict F1.</p>
          </div>
          <div class="card accent-blue">
            <div class="card-kicker blue">VIDEO-LEVEL METRIC</div>
            <p class="card-p" style="margin-top:6px;">Đánh giá tỷ lệ phát hiện đúng trên clip dương và tỷ lệ báo động giả (FA rate) trên clip giao thông bình thường.</p>
          </div>
          <div class="card accent-brown">
            <div class="card-kicker brown">LOCKED T4 CACHE REPLAY</div>
            <p class="card-p" style="margin-top:6px;">Tất cả 9 cấu hình chạy lại trên cùng cache detector/tracker (Kaggle Tesla T4) để đảm bảo công bằng tuyệt đối.</p>
          </div>
        </div>
        """,
        "Nguồn: configs/temporal_eval_protocol_v1.json · src/expanded_event_evaluator.py.",
    )
)

# 10 - Dev Fusion
dev_bars = "".join(
    bar_row(f"{r['metric']} · Primary", r["primary"], 90.0, "#1D5FD6")
    + bar_row(f"{r['metric']} · Secondary", r["secondary"], 90.0, "#0D9488")
    for r in metrics["dev_fusion"]
)
slides.append(
    slide_shell(
        10,
        "THỰC NGHIỆM · DEVELOPMENT",
        "Hiệu chuẩn Primary &amp; Secondary Fusion trên Development (75 video)",
        "Kết quả hiệu chuẩn ngưỡng trên 56 video dương và 19 video âm thuộc tập Development E3.",
        f"""
        <div class="grid-12">
          <div class="col-5" style="display:flex; flex-direction:column; gap:12px;">
            <div class="card accent-blue">
              <div class="card-kicker blue">PRIMARY · F0_AND (B1 ∧ B3_GRU ≥ 0,60)</div>
              <div class="stat-row">
                <div><div class="stat-num">43,59%</div><div class="stat-lbl">Strict F1</div></div>
                <div><div class="stat-num">77,27%</div><div class="stat-lbl">Precision</div></div>
                <div><div class="stat-num">30,36%</div><div class="stat-lbl">Recall</div></div>
              </div>
              <div class="card-p" style="margin-top:6px;">17 TP · 5 FP · 39 FN</div>
            </div>
            <div class="card accent-teal">
              <div class="card-kicker teal">SECONDARY · F3_OOF LOGISTIC (T0-LAST, 0,70)</div>
              <div class="stat-row">
                <div><div class="stat-num">42,11%</div><div class="stat-lbl">Strict F1</div></div>
                <div><div class="stat-num">80,00%</div><div class="stat-lbl">Precision</div></div>
                <div><div class="stat-num">28,57%</div><div class="stat-lbl">Recall</div></div>
              </div>
              <div class="card-p" style="margin-top:6px;">16 TP · 4 FP · 40 FN</div>
            </div>
          </div>
          <div class="col-7 card">
            <div class="card-kicker">SO SÁNH HIỆU NĂNG TRÊN DEVELOPMENT E3 (75 VIDEO)</div>
            <div class="bars-box" style="margin-top:8px;">
              {dev_bars}
            </div>
            <div class="sub-box"><strong>Lưu ý phạm vi:</strong> Tập Development dùng để hiệu chuẩn ngưỡng, không thay thế cho đánh giá độc lập.</div>
          </div>
        </div>
        """,
        "Nguồn: outputs/shared_evaluations/v025_e3_event_calibration_fusion/ · slides_metrics.json (dev_fusion).",
    )
)

# 11 - Generalization Drop
gen_bars = "".join(
    bar_row(f"{r['set']} · Primary", r["primary"], 50.0, "#1D5FD6")
    + bar_row(f"{r['set']} · Secondary", r["secondary"], 50.0, "#0D9488")
    for r in metrics["strict_f1_across_sets"]
)
slides.append(
    slide_shell(
        11,
        "THỰC NGHIỆM · TỔNG QUÁT HÓA",
        "Suy giảm tổng quát hóa: Development → Cohort B → Cohort C",
        "So sánh Strict Event F1 giữa tập hiệu chuẩn và các tập mở rộng / độc lập.",
        f"""
        <div class="grid-12">
          <div class="col-7 card">
            <div class="card-kicker">STRICT EVENT F1 (%) QUA CÁC TẬP ĐÁNH GIÁ</div>
            <div class="bars-box" style="margin-top:8px;">
              {gen_bars}
            </div>
          </div>
          <div class="col-5" style="display:flex; flex-direction:column; gap:12px;">
            <div class="card accent-coral">
              <div class="card-kicker coral">ĐỘ SỤT GIẢM NGHIÊM TRỌNG</div>
              <div class="big-delta">43,59% → 0,96%</div>
              <p class="card-p" style="margin-top:6px;">Strict F1 của Primary Fusion giảm từ <strong>43,59%</strong> (Dev 75 video) xuống <strong>9,03%</strong> (Cohort B 344 video) và chỉ còn <strong>0,96%</strong> trên Cohort C (102 video).</p>
            </div>
            <div class="card">
              <div class="card-kicker">NGUYÊN NHÂN CHÍNH</div>
              <p class="card-p" style="margin-top:6px;">Cohort C có tỷ lệ lớn video giao thông đông bình thường (<code>76/102</code> negative) từ các camera hoàn toàn mới ngoài phân bố train/dev.</p>
            </div>
          </div>
        </div>
        """,
        "Nguồn: final_eval_aggregated_v033.json · v025_e3_event_calibration_fusion · slides_metrics.json.",
    )
)

# 12 - Cohort C 9 configs
rows_html = "".join(
    f"""
    <tr>
      <td><strong>{r['config']}</strong></td>
      <td class="num">{r['tp']}</td>
      <td class="num fp">{r['fp']}</td>
      <td class="num">{r['fn']}</td>
      <td class="num">{r['p']}</td>
      <td class="num">{r['r']}</td>
      <td class="num"><strong>{r['f1']}</strong></td>
    </tr>
    """
    for r in metrics["all_9_cohort_c_strict"]
)
slides.append(
    slide_shell(
        12,
        "KẾT QUẢ · COHORT C",
        "Đánh giá độc lập Cohort C (102 video · 9 cấu hình khóa)",
        "Kết quả Strict Event trên 26 clip dương và 76 clip âm hoàn toàn độc lập nguồn với tập huấn luyện.",
        f"""
        <div class="card" style="padding:12px 16px;">
          <table class="data-table">
            <thead>
              <tr>
                <th>Cấu hình khóa (v033)</th>
                <th class="num">TP</th>
                <th class="num">FP</th>
                <th class="num">FN</th>
                <th class="num">Precision</th>
                <th class="num">Recall</th>
                <th class="num">Strict F1</th>
              </tr>
            </thead>
            <tbody>
              {rows_html}
            </tbody>
          </table>
        </div>
        """,
        "Nguồn: final_eval_aggregated_v033.json · phase_a_corrected_b0_b1_results.json (v036).",
        "Kiểm chứng Parity v036 (tách riêng khỏi bảng v033): khi bỏ cap 1-event cho B0 (quiet=30), FP tăng 72 → 552 nhưng strict TP giữ nguyên 1/26.",
    )
)

# 13 - Failure Analysis
fp_bars = "".join(
    bar_row(f"{r['config']} · UA-DETRAC", r["detrac"], 1650.0, "#E65D36", " FP")
    + bar_row(f"{r['config']} · TAD Neg", r["tad"], 1650.0, "#6B7280", " FP")
    for r in metrics["fp_sources_cohort_c"]
)
slides.append(
    slide_shell(
        13,
        "PHÂN TÍCH LỖI",
        "Nguồn gốc False Positive trên Cohort C &amp; Giới hạn quan sát",
        "Hầu hết báo động giả tập trung trên chuỗi giao thông đông UA-DETRAC và các cặp phương tiện rời rạc.",
        f"""
        <div class="grid-12">
          <div class="col-7" style="display:flex; flex-direction:column; gap:10px;">
            <div class="card">
              <div class="card-kicker">PHÂN BỐ NGUỒN FALSE POSITIVE TRÊN COHORT C (EVENT FP)</div>
              <div class="bars-box" style="margin-top:8px;">
                {fp_bars}
              </div>
            </div>
            <div class="grid-2">
              <div class="card accent-coral"><div class="card-p"><strong>94,74%</strong> video-level FA của B0 trên negative Cohort C.</div></div>
              <div class="card accent-teal"><div class="card-p"><strong>96,4%</strong> cảnh báo âm của TimeAware đến từ các <code>pair_id</code> khác nhau.</div></div>
            </div>
          </div>
          <div class="col-5" style="display:flex; flex-direction:column; gap:10px;">
            <div class="img-card" style="display:flex; flex-direction:column;">
              <img src="{img_uri('batch1_spot_check.jpg')}" alt="Tình huống giao thông đông gây báo giả" style="height:260px; object-fit:contain; background:#141414;" />
              <div class="img-caption">Kiểm tra trực quan cảnh giao thông đông (v034)</div>
            </div>
            <div class="card"><div class="card-p"><strong>Thận trọng khoa học:</strong> Đầu ra E3 lưu ở mức cặp/event nên chưa đủ bằng chứng từng frame cho mọi trường hợp biên.</div></div>
          </div>
        </div>
        """,
        "Nguồn: v034 Post-Evaluation Failure Analysis · slides_metrics.json (fp_sources_cohort_c).",
    )
)

# 14 - System Benchmark
fps_bars = "".join(
    bar_row(r["stage"], r["fps"], 45.0, "#E65D36" if "Fusion" in r["stage"] else "#1D5FD6", " FPS")
    for r in metrics["benchmark_fps"]
)
slides.append(
    slide_shell(
        14,
        "HIỆU NĂNG HỆ THỐNG",
        "Benchmark tốc độ &amp; VRAM trên RTX 3050 Ti Laptop GPU",
        "Đo thực tế trên 755 khung hình (5 video) ở chế độ đơn luồng và mô phỏng 2 luồng xen kẽ.",
        f"""
        <div class="grid-12">
          <div class="col-7 card">
            <div class="card-kicker">THÔNG LƯỢNG ĐƠN LUỒNG TỪNG TẦNG (FPS)</div>
            <div class="bars-box" style="margin-top:8px;">
              {fps_bars}
            </div>
            <div class="sub-box" style="display:flex; justify-content:space-between;">
              <span>Mốc thời gian thực CCTV:</span>
              <span><strong>25 FPS</strong> (PAL) · <strong>30 FPS</strong> (NTSC/HD) · Fusion: <strong style="color:#E65D36;">20,65 FPS</strong></span>
            </div>
          </div>
          <div class="col-5" style="display:flex; flex-direction:column; gap:12px;">
            <div class="card">
              <div class="card-kicker">CHỈ SỐ HỆ THỐNG (PRIMARY FUSION E2E)</div>
              <div class="stat-grid-2">
                <div><div class="stat-num">44,41 ms</div><div class="stat-lbl">Độ trễ p50</div></div>
                <div><div class="stat-num">60,07 ms</div><div class="stat-lbl">Độ trễ p95</div></div>
                <div><div class="stat-num" style="color:#1D5FD6;">1.057,8 MB</div><div class="stat-lbl">CUDA Process VRAM</div></div>
                <div><div class="stat-num" style="color:#0D9488;">9,69 FPS</div><div class="stat-lbl">Mỗi luồng (2-stream: 19,38 agg)</div></div>
              </div>
            </div>
            <div class="card accent-coral">
              <div class="card-kicker coral">ĐÁNH GIÁ KHẢ NĂNG REAL-TIME</div>
              <p class="card-p" style="margin-top:6px;">Đạt thời gian thực với luồng <strong>15–20 FPS</strong>; chưa đạt ngưỡng <strong>25–30 FPS</strong> liên tục ở cấu hình độ phân giải 960×960 hiện tại.</p>
            </div>
          </div>
        </div>
        """,
        "Nguồn: v026 system_performance_benchmark (NVIDIA GeForce RTX 3050 Ti Laptop GPU).",
    )
)

# 15 - Conclusion
slides.append(
    slide_shell(
        15,
        "KẾT LUẬN",
        "Tổng kết nghiên cứu B0 → E3 &amp; Trả lời RQ1 / RQ2",
        "Tách bạch kết quả đã kiểm chứng trên Development, giới hạn trên Cohort C và hiệu năng phần cứng.",
        """
        <div class="grid-3">
          <div class="card">
            <div class="stat-num" style="color:#E65D36;">70,63%</div>
            <div class="card-p">mAP50 trên 307 val (B0 V12); thứ tự thời gian đóng góp +4,04 đến +7,47 đpt PR-AUC.</div>
          </div>
          <div class="card">
            <div class="stat-num" style="color:#1D5FD6;">−50,7% / −76,3%</div>
            <div class="card-p">Mức giảm FP của Primary / Secondary Fusion so với nhánh chuyển động đơn lẻ trên Cohort C.</div>
          </div>
          <div class="card">
            <div class="stat-num" style="color:#0D9488;">20,65 FPS · 1,06 GB</div>
            <div class="card-p">Thông lượng &amp; VRAM của Primary Fusion trên RTX 3050 Ti Laptop GPU.</div>
          </div>
        </div>
        <div class="grid-2" style="margin-top:14px;">
          <div class="card accent-blue">
            <div class="card-kicker blue">TRẢ LỜI RQ1 · HIỆU QUẢ &amp; GIỚI HẠN</div>
            <p class="card-p" style="margin-top:6px;">Học chuỗi thời gian và Fusion giảm đáng kể báo giả so với từng nhánh đơn lẻ, nhưng Strict F1 trên Cohort C độc lập vẫn rất thấp (<strong>0,96%–1,45%</strong>) do hàng trăm/nghìn FP từ UA-DETRAC.</p>
          </div>
          <div class="card accent-teal">
            <div class="card-kicker teal">TRẢ LỜI RQ2 · TÍNH KHẢ THI PHẦN CỨNG</div>
            <p class="card-p" style="margin-top:6px;">VRAM gọn nhẹ (~1,06 GB), đáp ứng 20,65 FPS đơn luồng (p50 = 44,41 ms), phù hợp camera 15–20 FPS nhưng cần tối ưu thêm để đạt 25–30 FPS.</p>
          </div>
        </div>
        """,
        "Nguồn: Tổng hợp kết quả v024, v025, v026, v033, v034, v036.",
        "Đóng góp: hoàn thiện pipeline hai nhánh nhân quả B0–E3, cách ly nguồn v009, giao thức Strict [+0,50 s] và bộ đối chứng khóa 408 video.",
    )
)

html_doc = f"""<!DOCTYPE html>
<html lang="vi">
<head>
<meta charset="utf-8" />
<title>SLIDE_NGHIEN_CUU_B0_E3</title>
<style>
  @page {{
    size: 13.333in 7.5in;
    margin: 0;
  }}
  * {{
    box-sizing: border-box;
    -webkit-print-color-adjust: exact !important;
    print-color-adjust: exact !important;
  }}
  html, body {{
    margin: 0;
    padding: 0;
    font-family: "Times New Roman", Times, serif;
    color: #1D1B1A;
    background: #FBF8F3;
  }}
  .slide {{
    width: 13.333in;
    height: 7.5in;
    padding: 0.34in 0.50in 0.28in 0.50in;
    position: relative;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
    page-break-after: always;
    break-after: page;
    overflow: hidden;
    background:
      radial-gradient(circle at 92% 48%, rgba(230, 93, 54, 0.18) 0%, rgba(252, 226, 212, 0.25) 32%, transparent 62%),
      linear-gradient(125deg, #FBF8F3 0%, #FDFBF8 58%, #FCEAE0 100%);
  }}
  .slide:last-child {{
    page-break-after: auto;
  }}
  .top-bar {{
    display: flex;
    justify-content: space-between;
    align-items: center;
    font-size: 11px;
    letter-spacing: 0.08em;
    font-weight: 700;
    color: #3E3834;
    flex-shrink: 0;
  }}
  .brand {{
    display: flex;
    align-items: center;
    gap: 8px;
  }}
  .pill {{
    width: 5px;
    height: 15px;
    background: #E65D36;
    border-radius: 3px;
    display: inline-block;
  }}
  .section-tag {{
    color: #7D7168;
    font-weight: 600;
  }}
  .title-block {{
    margin-top: 6px;
    margin-bottom: 10px;
    flex-shrink: 0;
  }}
  .title-block h1 {{
    font-family: "Times New Roman", Times, serif;
    font-size: 32px;
    font-weight: 700;
    line-height: 1.18;
    margin: 0;
    color: #1D1B1A;
  }}
  .subtitle {{
    font-size: 15.5px;
    color: #6E655F;
    margin-top: 4px;
  }}
  .content {{
    flex: 1;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
    gap: 14px;
    padding: 4px 0;
  }}
  .cover-grid {{
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 32px;
    align-items: center;
    flex: 1;
  }}
  .cover-title {{
    font-family: "Times New Roman", Times, serif;
    font-size: 46px;
    line-height: 1.15;
    font-weight: 700;
    margin: 0;
    color: #1D1B1A;
  }}
  .cover-title .accent {{
    color: #E65D36;
  }}
  .cover-sub {{
    font-size: 18px;
    line-height: 1.5;
    color: #5C534E;
    margin: 18px 0 22px 0;
  }}
  .cover-meta {{
    display: flex;
    flex-direction: column;
    gap: 8px;
    font-size: 15.5px;
    color: #4A423E;
    border-top: 1px solid #E5DBD0;
    padding-top: 14px;
  }}
  .card {{
    background: #FFFFFF;
    border: 1px solid #EAE0D6;
    border-radius: 8px;
    padding: 16px 20px;
    box-shadow: 0 2px 10px rgba(29, 27, 26, 0.03);
    display: flex;
    flex-direction: column;
    justify-content: flex-start;
  }}
  .img-card {{
    background: #FFFFFF;
    border: 1px solid #EAE0D6;
    border-radius: 8px;
    padding: 12px;
    box-shadow: 0 4px 16px rgba(29, 27, 26, 0.06);
  }}
  .img-card img {{
    width: 100%;
    height: 390px;
    object-fit: cover;
    border-radius: 4px;
    display: block;
  }}
  .img-caption {{
    font-family: "Times New Roman", Times, serif;
    font-size: 14px;
    font-weight: 700;
    color: #2E2926;
    margin-top: 8px;
  }}
  .grid-2 {{ display: grid; grid-template-columns: 1fr 1fr; gap: 16px; flex: 1; align-items: stretch; }}
  .grid-3 {{ display: grid; grid-template-columns: 1fr 1fr 1fr; gap: 16px; align-items: stretch; }}
  .grid-12 {{ display: grid; grid-template-columns: repeat(12, 1fr); gap: 16px; flex: 1; align-items: stretch; }}
  .col-5 {{ grid-column: span 5; }}
  .col-6 {{ grid-column: span 6; }}
  .col-7 {{ grid-column: span 7; }}
  .accent-coral {{ border-left: 4px solid #E65D36; }}
  .accent-blue {{ border-left: 4px solid #1D5FD6; }}
  .accent-teal {{ border-left: 4px solid #0D9488; }}
  .accent-green {{ border-left: 4px solid #1E8E5A; }}
  .accent-brown {{ border-left: 4px solid #8C6D53; }}
  .accent-gray {{ border-left: 4px solid #6B7280; }}
  .card-kicker {{
    font-size: 12.5px;
    font-weight: 700;
    letter-spacing: 0.05em;
    color: #7D7168;
  }}
  .card-kicker.coral {{ color: #E65D36; }}
  .card-kicker.blue {{ color: #1D5FD6; }}
  .card-kicker.teal {{ color: #0D9488; }}
  .card-kicker.green {{ color: #1E8E5A; }}
  .card-kicker.brown {{ color: #8C6D53; }}
  .card-h {{
    font-family: "Times New Roman", Times, serif;
    font-size: 19.5px;
    font-weight: 700;
    margin-top: 6px;
    color: #1D1B1A;
  }}
  .card-p {{
    font-size: 15px;
    line-height: 1.5;
    color: #4A423E;
    margin: 6px 0 0 0;
  }}
  code {{
    background: #F4ECE4;
    padding: 1px 5px;
    border-radius: 3px;
    font-family: Consolas, monospace;
    font-size: 13px;
    color: #23201E;
  }}
  .callout {{
    background: #F9ECE6;
    border: 1px solid #F2D6C9;
    border-radius: 6px;
    padding: 10px 16px;
    font-size: 14px;
    font-weight: 700;
    color: #2E2926;
    margin-top: 6px;
    flex-shrink: 0;
  }}
  .footer {{
    border-top: 1px solid #E5DBD0;
    padding-top: 7px;
    margin-top: 6px;
    display: flex;
    justify-content: space-between;
    font-size: 12px;
    color: #7D7168;
    flex-shrink: 0;
  }}
  .page-num {{ font-weight: 700; color: #5C534E; }}
  .clean-list {{
    margin: 0;
    padding-left: 18px;
    font-size: 15px;
    line-height: 1.55;
    color: #4A423E;
  }}
  .clean-list li {{ margin-bottom: 6px; }}
  .sub-box {{
    margin-top: 12px;
    background: #FBF7F2;
    border: 1px solid #EAE0D6;
    border-radius: 5px;
    padding: 10px 12px;
    font-size: 13.5px;
    color: #5C534E;
  }}
  .split-head {{
    display: flex;
    justify-content: space-between;
    font-size: 14px;
    margin-bottom: 5px;
  }}
  .split-bar {{
    height: 18px;
    background: #EFE7DE;
    border-radius: 4px;
    overflow: hidden;
    display: flex;
  }}
  .legend-row {{
    display: flex;
    gap: 20px;
    font-size: 13.5px;
    color: #4A423E;
  }}
  .dot {{
    width: 11px;
    height: 11px;
    border-radius: 2px;
    display: inline-block;
    margin-right: 6px;
  }}
  .bars-box {{
    display: flex;
    flex-direction: column;
    gap: 10px;
    flex: 1;
    justify-content: center;
  }}
  .bar-item {{
    display: grid;
    grid-template-columns: 245px 1fr 84px;
    gap: 12px;
    align-items: center;
    font-size: 13.5px;
  }}
  .bar-label {{
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
  }}
  .bar-track {{
    height: 16px;
    background: #F1E9E0;
    border-radius: 3px;
    overflow: hidden;
  }}
  .bar-fill {{
    height: 100%;
    border-radius: 3px;
  }}
  .bar-val {{
    text-align: right;
    font-weight: 700;
    font-variant-numeric: tabular-nums;
  }}
  .arch-wrap {{
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 10px;
    flex: 1.3;
  }}
  .arch-col {{
    display: flex;
    flex-direction: column;
  }}
  .arch-node {{
    background: #FFFFFF;
    border: 1px solid #EAE0D6;
    border-radius: 8px;
    padding: 16px 16px;
    box-shadow: 0 2px 8px rgba(29, 27, 26, 0.03);
  }}
  .arch-node.dark {{ border-top: 4px solid #23201E; }}
  .arch-node.blue {{ border-top: 4px solid #1D5FD6; }}
  .arch-node.teal {{ border-top: 4px solid #0D9488; }}
  .arch-node.coral {{ border-top: 4px solid #E65D36; }}
  .node-tag {{ font-size: 11px; font-weight: 700; letter-spacing: 0.06em; color: #7D7168; }}
  .node-tag.blue {{ color: #1D5FD6; }}
  .node-tag.teal {{ color: #0D9488; }}
  .node-tag.coral {{ color: #E65D36; }}
  .node-title {{ font-family: "Times New Roman", Times, serif; font-size: 17px; font-weight: 700; margin-top: 5px; }}
  .node-sub {{ font-size: 13.5px; color: #5C534E; margin-top: 5px; line-height: 1.4; }}
  .arch-arrow {{ font-size: 24px; font-weight: 700; color: #8C6D53; }}
  .card-head-row {{ display: flex; justify-content: space-between; align-items: center; }}
  .badge-pill {{ background: #F4ECE4; font-size: 12.5px; font-weight: 700; padding: 3px 10px; border-radius: 99px; color: #3E3834; }}
  .timeline-bar {{
    display: flex;
    height: 54px;
    border-radius: 6px;
    overflow: hidden;
    margin-top: 14px;
    font-size: 14.5px;
    font-weight: 700;
  }}
  .tl-seg {{
    display: flex;
    align-items: center;
    justify-content: center;
    padding: 0 12px;
  }}
  .tl-seg.early {{ width: 28%; background: #EFE7DE; color: #5C534E; }}
  .tl-seg.strict {{ width: 38%; background: #1E8E5A; color: #FFFFFF; }}
  .tl-seg.late {{ width: 34%; background: #F9DCD4; color: #B83A1A; }}
  .tl-note {{ font-size: 14px; color: #5C534E; margin-top: 10px; }}
  .stat-row {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 10px; margin-top: 10px; }}
  .stat-grid-2 {{ display: grid; grid-template-columns: 1fr 1fr; gap: 12px; margin-top: 10px; }}
  .stat-num {{ font-family: "Times New Roman", Times, serif; font-size: 27px; font-weight: 700; color: #1D1B1A; }}
  .stat-lbl {{ font-size: 12.5px; color: #7D7168; }}
  .big-delta {{ font-family: "Times New Roman", Times, serif; font-size: 32px; font-weight: 700; color: #E65D36; margin-top: 6px; }}
  .data-table {{ width: 100%; border-collapse: collapse; font-size: 14.5px; }}
  .data-table th {{ text-align: left; border-bottom: 2px solid #23201E; padding: 8px 10px; color: #5C534E; font-size: 12.5px; text-transform: uppercase; }}
  .data-table td {{ border-bottom: 1px solid #EFE7DE; padding: 9px 10px; }}
  .data-table .num {{ text-align: right; font-variant-numeric: tabular-nums; }}
  .data-table .fp {{ color: #E65D36; font-weight: 700; }}
</style>
</head>
<body>
{''.join(slides)}
</body>
</html>
"""

OUT_HTML.write_text(html_doc, encoding="utf-8")
print(f"Wrote {OUT_HTML} ({len(slides)} slides)")
