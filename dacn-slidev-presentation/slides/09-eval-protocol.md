<div class="ed-slide justify-between">
  <div class="ed-vertical-tag">GIAO THỨC ĐÁNH GIÁ</div>
  <div class="ed-header">
    <div>
      <div class="ed-kicker">03 · Phương pháp nghiên cứu</div>
      <h2 class="ed-title">Giao thức đánh giá Strict [+0,50 s] so với Video-level</h2>
    </div>
    <div class="ed-num">09</div>
  </div>
  <div class="my-auto flex flex-col gap-3">
    <EvalWindowDiagram />
    <div class="grid grid-cols-3 gap-3 text-xs">
      <div class="ed-card bg-white border-t-4 border-t-[#18a558]">
        <strong class="text-[#18a558]">Strict Event Metric</strong>
        <p class="text-[#4a4a46] mt-1">Chỉ tính 1 TP cho cảnh báo đầu tiên rơi đúng vào <code class="text-xs">[t_impact, t_impact + 0,50 s]</code>; cảnh báo ngoài cửa sổ tính là FP.</p>
      </div>
      <div class="ed-card bg-white border-t-4 border-t-[#1d5fd6]">
        <strong class="text-[#1d5fd6]">Video-level Metric</strong>
        <p class="text-[#4a4a46] mt-1">Đo mức độ phát hiện theo clip (có báo động trên clip dương hay báo giả trên clip âm bình thường).</p>
      </div>
      <div class="ed-card bg-white border-t-4 border-t-[#6b7280]">
        <strong class="text-[#141414]">Đánh giá đồng nhất (Locked Replay)</strong>
        <p class="text-[#4a4a46] mt-1">Tất cả 9 cấu hình chạy trên cùng cache detector/tracker (Kaggle Tesla T4) và cùng protocol khóa.</p>
      </div>
    </div>
  </div>
  <div class="ed-footer">
    <span>Nguồn: configs/temporal_eval_protocol_v1.json · src/expanded_event_evaluator.py</span>
    <span>Slide 09 / 15</span>
  </div>
</div>
