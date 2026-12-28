<div class="ed-slide justify-between">
  <div class="ed-vertical-tag">KẾT QUẢ · TỔNG QUÁT HÓA</div>
  <div class="ed-header">
    <div>
      <div class="ed-kicker">04 · Thực nghiệm và kết quả</div>
      <h2 class="ed-title">Suy giảm tổng quát hóa: Development → Cohort B → Cohort C</h2>
    </div>
    <div class="ed-num">11</div>
  </div>
  <div class="grid grid-cols-12 gap-5 my-auto items-center">
    <div class="col-span-7">
      <InteractiveBarChart
        title="Strict Event F1 (%) qua các tập đánh giá"
        :items="metrics.strict_f1_across_sets"
        labelKey="set"
        :series="[
          { key: 'primary', label: 'Primary F0_AND (%)', color: '#1d5fd6' },
          { key: 'secondary', label: 'Secondary F3 (%)', color: '#0d9488' }
        ]"
        unit="%"
        :maxVal="50"
      />
    </div>
    <div class="col-span-5 flex flex-col gap-3">
      <div class="ed-card bg-white border-l-4 border-l-[#d94f3d]">
        <div class="text-xs font-bold uppercase text-[#d94f3d]">Khoảng cách tổng quát hóa lớn</div>
        <div class="text-2xl font-extrabold text-[#141414] mt-1">43,59% → 0,96%</div>
        <p class="text-xs text-[#4a4a46] mt-1.5 leading-relaxed">
          Strict F1 của Primary Fusion giảm mạnh từ <strong>43,59%</strong> (Dev 75 video) xuống <strong>9,03%</strong> (Cohort B 344 video) và còn <strong>0,96%</strong> trên Cohort C (102 video độc lập).
        </p>
      </div>
      <div class="ed-card bg-white text-xs text-[#4a4a46]">
        <strong class="text-[#141414]">Vì sao sụt giảm?</strong> Cohort C chứa tỷ lệ lớn clip giao thông đông bình thường (<code class="text-xs">76/102</code> negative) từ domain chưa từng thấy trong train/dev.
      </div>
    </div>
  </div>
  <div class="ed-footer">
    <span>Nguồn: final_eval_aggregated_v033.json · v025_e3_event_calibration_fusion · slides_metrics.json</span>
    <span>Slide 11 / 15</span>
  </div>
</div>

<script setup>
import metrics from '../data/slides_metrics.json'
</script>
