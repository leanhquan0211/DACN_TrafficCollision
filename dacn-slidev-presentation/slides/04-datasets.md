<div class="ed-slide justify-between">
  <div class="ed-vertical-tag">DỮ LIỆU &amp; TÁCH NGUỒN</div>
  <div class="ed-header">
    <div>
      <div class="ed-kicker">02 · Kiến trúc và dữ liệu</div>
      <h2 class="ed-title">Dữ liệu công khai, cách ly v009 &amp; Bộ đánh giá 408 video</h2>
    </div>
    <div class="ed-num">04</div>
  </div>
  <div class="grid grid-cols-12 gap-5 my-auto items-stretch">
    <div class="col-span-5 flex flex-col gap-3">
      <div class="ed-card bg-white flex-1">
        <div class="text-xs font-bold uppercase tracking-wider text-[#4a4a46] mb-2">4 Nguồn dữ liệu công khai</div>
        <ul class="ed-bullets">
          <li><strong class="text-[#18a558]">ACCIDENT:</strong> Video va chạm CCTV thực tế (nhãn dương).</li>
          <li><strong class="text-[#18a558]">TAD:</strong> Cao tốc gồm cả clip va chạm và giao thông bình thường.</li>
          <li><strong class="text-[#6b7280]">UA-DETRAC:</strong> Camera giao thông đông xe bình thường (nhãn âm khó).</li>
          <li><strong class="text-[#1d5fd6]">CADP (001407):</strong> Tham chiếu ground-truth đối chứng.</li>
        </ul>
        <div class="mt-3 pt-2.5 border-t border-[#edeae0] text-xs text-[#4a4a46]">
          <strong>Quy tắc cách ly v009:</strong> Tách tuyệt đối theo <code class="text-xs">source_group</code> và camera trùng lặp trước khi train/eval.
        </div>
      </div>
    </div>
    <div class="col-span-7 flex flex-col gap-3">
      <div class="ed-card bg-white">
        <div class="flex justify-between items-baseline mb-2">
          <span class="text-xs font-bold uppercase tracking-wider text-[#4a4a46]">Phân bố 408 video đánh giá cuối (v033)</span>
          <span class="text-xs text-[#7a7870]">Đơn vị: video</span>
        </div>
        <div class="flex flex-col gap-3">
          <div>
            <div class="flex justify-between text-xs font-semibold mb-1">
              <span>Development E3 (Hiệu chuẩn Fusion)</span>
              <span>75 video (56 Dương · 19 Âm)</span>
            </div>
            <div class="h-4 bg-[#edeae0] rounded flex overflow-hidden">
              <div class="bg-[#18a558] h-full" style="width: 74.7%" title="Positive: 56"></div>
              <div class="bg-[#6b7280] h-full" style="width: 25.3%" title="Negative: 19"></div>
            </div>
          </div>
          <div>
            <div class="flex justify-between text-xs font-semibold mb-1">
              <span>Extended Cohort B (Tổng hợp mở rộng)</span>
              <span>344 video</span>
            </div>
            <div class="h-4 bg-[#edeae0] rounded flex overflow-hidden">
              <div class="bg-[#1d5fd6] h-full" style="width: 84.3%"></div>
            </div>
          </div>
          <div>
            <div class="flex justify-between text-xs font-semibold mb-1">
              <span>Independent Cohort C (Kiểm thử độc lập — 0% trùng nguồn train)</span>
              <span>102 video (26 Dương · 76 Âm)</span>
            </div>
            <div class="h-4 bg-[#edeae0] rounded flex overflow-hidden">
              <div class="bg-[#18a558] h-full" style="width: 25.5%" title="Positive: 26"></div>
              <div class="bg-[#6b7280] h-full" style="width: 74.5%" title="Negative: 76"></div>
            </div>
          </div>
        </div>
        <div class="flex gap-4 mt-3 text-[11px] text-[#4a4a46]">
          <span class="flex items-center gap-1.5"><span class="w-2.5 h-2.5 rounded-xs bg-[#18a558] inline-block"></span>Clip va chạm (Positive)</span>
          <span class="flex items-center gap-1.5"><span class="w-2.5 h-2.5 rounded-xs bg-[#6b7280] inline-block"></span>Giao thông bình thường (Negative)</span>
        </div>
      </div>
    </div>
  </div>
  <div class="ed-footer">
    <span>Nguồn: final_eval_aggregated_v033.json · v025_e3_event_calibration_fusion · Quy ước màu: xám trung tính = negative</span>
    <span>Slide 04 / 15</span>
  </div>
</div>
