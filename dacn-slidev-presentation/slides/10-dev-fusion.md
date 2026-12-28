<div class="ed-slide justify-between">
  <div class="ed-vertical-tag">KẾT QUẢ · DEVELOPMENT</div>
  <div class="ed-header">
    <div>
      <div class="ed-kicker">04 · Thực nghiệm và kết quả</div>
      <h2 class="ed-title">Hiệu chuẩn Primary &amp; Secondary Fusion trên Development (75 video)</h2>
    </div>
    <div class="ed-num">10</div>
  </div>
  <div class="grid grid-cols-12 gap-5 my-auto items-center">
    <div class="col-span-5 flex flex-col gap-3">
      <div class="ed-card bg-white border-l-4 border-l-[#1d5fd6]">
        <div class="text-xs font-bold uppercase text-[#1d5fd6]">Primary Fusion · F0_AND (B1 AND B3_GRU ≥ 0,60)</div>
        <div class="grid grid-cols-3 gap-2 mt-2">
          <div><div class="text-xl font-extrabold text-[#141414]">43,59%</div><div class="text-[11px] text-[#7a7870]">Strict F1</div></div>
          <div><div class="text-xl font-extrabold text-[#141414]">77,27%</div><div class="text-[11px] text-[#7a7870]">Precision</div></div>
          <div><div class="text-xl font-extrabold text-[#141414]">30,36%</div><div class="text-[11px] text-[#7a7870]">Recall</div></div>
        </div>
        <div class="text-[11px] text-[#4a4a46] mt-2">17 TP · 5 FP · 39 FN trên 75 video Dev</div>
      </div>
      <div class="ed-card bg-white border-l-4 border-l-[#0d9488]">
        <div class="text-xs font-bold uppercase text-[#0d9488]">Secondary Fusion · F3_OOF Logistic (T0-last, thr=0,70)</div>
        <div class="grid grid-cols-3 gap-2 mt-2">
          <div><div class="text-xl font-extrabold text-[#141414]">42,11%</div><div class="text-[11px] text-[#7a7870]">Strict F1</div></div>
          <div><div class="text-xl font-extrabold text-[#141414]">80,00%</div><div class="text-[11px] text-[#7a7870]">Precision</div></div>
          <div><div class="text-xl font-extrabold text-[#141414]">28,57%</div><div class="text-[11px] text-[#7a7870]">Recall</div></div>
        </div>
        <div class="text-[11px] text-[#4a4a46] mt-2">16 TP · 4 FP · 40 FN trên 75 video Dev</div>
      </div>
    </div>
    <div class="col-span-7 flex flex-col gap-3">
      <InteractiveBarChart
        title="So sánh Primary vs Secondary Fusion trên Development E3 (75 video)"
        :items="metrics.dev_fusion"
        labelKey="metric"
        :series="[
          { key: 'primary', label: 'Primary F0_AND (%)', color: '#1d5fd6' },
          { key: 'secondary', label: 'Secondary F3 (%)', color: '#0d9488' }
        ]"
        unit="%"
        :maxVal="90"
      />
      <div class="ed-card bg-[#f7f5ee] text-xs text-[#4a4a46]">
        <strong>Lưu ý phạm vi:</strong> Tập Development gồm <strong>56 video dương + 19 video âm</strong>, dùng để hiệu chuẩn ngưỡng — không phải tập kiểm thử độc lập.
      </div>
    </div>
  </div>
  <div class="ed-footer">
    <span>Nguồn: outputs/shared_evaluations/v025_e3_event_calibration_fusion/ · slides_metrics.json (dev_fusion)</span>
    <span>Slide 10 / 15</span>
  </div>
</div>

<script setup>
import metrics from '../data/slides_metrics.json'
</script>
