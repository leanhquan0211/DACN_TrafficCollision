<div class="ed-slide justify-between">
  <div class="ed-vertical-tag">PHƯƠNG PHÁP · B0</div>
  <div class="ed-header">
    <div>
      <div class="ed-kicker">03 · Phương pháp nghiên cứu</div>
      <h2 class="ed-title">B0 — Phát hiện vùng va chạm theo từng frame (YOLOv8s)</h2>
    </div>
    <div class="ed-num">05</div>
  </div>
  <div class="grid grid-cols-12 gap-5 my-auto items-center">
    <div class="col-span-7 flex flex-col gap-3">
      <InteractiveBarChart
        title="B0 Kaggle Validation (cùng tập 307 ảnh val)"
        :items="metrics.b0_kaggle_runs"
        labelKey="run"
        :series="[
          { key: 'map50', label: 'mAP@50 (%)', color: '#1d5fd6' },
          { key: 'map50_95', label: 'mAP@50-95 (%)', color: '#0d9488' }
        ]"
        unit="%"
        :maxVal="80"
      />
      <div class="ed-card bg-white text-xs text-[#4a4a46]">
        <strong class="text-[#141414]">Cấu hình V12 được chọn:</strong> YOLOv8s @ 960×960 FP32 (<code class="text-xs">70,63%</code> mAP50, <code class="text-xs">56,10%</code> mAP50-95).
        <span class="block mt-1 text-[11px] text-[#7a7870]">
          Lưu ý tách split: chạy local <code>b0_s960_v1</code> đạt 68,60% mAP50 trên tập val khác nên không gộp chung vào biểu đồ V9–V12.
        </span>
      </div>
    </div>
    <div class="col-span-5">
      <div class="ed-card p-2 bg-white">
        <img src="../assets/images/b0_val_sample.jpg" class="w-full h-56 object-cover rounded" alt="Ảnh validation dự đoán của mô hình B0 YOLOv8s" />
        <div class="text-[11px] text-[#7a7870] mt-1.5 flex justify-between">
          <span>B0 V12 · Dự đoán bounding-box va chạm</span>
          <span>conf ≥ 0,27</span>
        </div>
      </div>
    </div>
  </div>
  <div class="ed-footer">
    <span>Nguồn: docs/BAO_CAO_TIEN_DO_DACN.md · slides_metrics.json (b0_kaggle_runs)</span>
    <span>Slide 05 / 15</span>
  </div>
</div>

<script setup>
import metrics from '../data/slides_metrics.json'
</script>
