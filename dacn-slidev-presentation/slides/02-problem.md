<div class="ed-slide justify-between">
  <div class="ed-vertical-tag">TỔNG QUAN ĐỀ TÀI</div>
  <div class="ed-header">
    <div>
      <div class="ed-kicker">01 · Tổng quan đề tài</div>
      <h2 class="ed-title">Bài toán cảnh báo va chạm nhân quả &amp; Câu hỏi nghiên cứu</h2>
    </div>
    <div class="ed-num">02</div>
  </div>
  <div class="grid grid-cols-3 gap-4 my-auto">
    <div class="ed-card bg-white border-t-4 border-t-[#1d5fd6]">
      <div class="text-xs font-bold uppercase text-[#1d5fd6]">1. Mơ hồ ngoại hình</div>
      <div class="text-sm font-bold text-[#141414] mt-1">B0 đơn khung hình dễ báo giả</div>
      <p class="text-xs text-[#4a4a46] mt-1.5 leading-relaxed">
        Detector tĩnh dễ nhầm mật độ xe dày, bóng đổ hoặc xe dừng đèn đỏ thành va chạm (<strong>94,74%</strong> video-level FA trên negative Cohort C).
      </p>
    </div>
    <div class="ed-card bg-white border-t-4 border-t-[#0d9488]">
      <div class="text-xs font-bold uppercase text-[#0d9488]">2. Gần nhau ≠ Va chạm</div>
      <div class="text-sm font-bold text-[#141414] mt-1">Góc chiếu phối cảnh gây nhiễu</div>
      <p class="text-xs text-[#4a4a46] mt-1.5 leading-relaxed">
        Chồng lấn bounding-box trên mặt phẳng ảnh 2D thường xảy ra ở ngã tư đông hoặc cao tốc dù hai xe không va chạm vật lý.
      </p>
    </div>
    <div class="ed-card bg-white border-t-4 border-t-[#18a558]">
      <div class="text-xs font-bold uppercase text-[#18a558]">3. Ràng buộc nhân quả</div>
      <div class="text-sm font-bold text-[#141414] mt-1">Định vị tức thời [+0,50 s]</div>
      <p class="text-xs text-[#4a4a46] mt-1.5 leading-relaxed">
        Cảnh báo CCTV thực tế chỉ dùng dữ liệu quá khứ/hiện tại và phải phát hiện đúng cửa sổ <code class="text-xs">[t_impact, t_impact + 0,50 s]</code>.
      </p>
    </div>
  </div>
  <div class="grid grid-cols-2 gap-4">
    <div class="ed-card bg-white border-l-4 border-l-[#1d5fd6]">
      <div class="text-[11px] font-bold uppercase tracking-wider text-[#1d5fd6]">RQ1 · Độ chính xác &amp; Giảm báo động giả</div>
      <p class="text-xs text-[#141414] mt-1 leading-relaxed">
        Học chuỗi thời gian và diễn tiến quỹ đạo theo cặp xe có giảm báo động giả trên cảnh khó mà vẫn giữ recall tương đương so với B0/B1 đơn thuần không?
      </p>
    </div>
    <div class="ed-card bg-white border-l-4 border-l-[#0d9488]">
      <div class="text-[11px] font-bold uppercase tracking-wider text-[#0d9488]">RQ2 · Chi phí tính toán &amp; Thời gian thực</div>
      <p class="text-xs text-[#141414] mt-1 leading-relaxed">
        Mức cải thiện có tương xứng với chi phí FPS, độ trễ và VRAM trên GPU laptop phổ thông (RTX 3050 Ti) khi chạy pipeline hợp nhất không?
      </p>
    </div>
  </div>
  <div class="ed-footer">
    <span>Nguồn: docs/BAO_CAO_TIEN_DO_DACN.md · v034/v033 Cohort C</span>
    <span>Slide 02 / 15</span>
  </div>
</div>
