<div class="ed-slide justify-between">
  <div class="ed-vertical-tag">KẾT QUẢ · COHORT C</div>
  <div class="ed-header">
    <div>
      <div class="ed-kicker">04 · Thực nghiệm và kết quả</div>
      <h2 class="ed-title">Đánh giá độc lập Cohort C (102 video · 9 cấu hình khóa)</h2>
    </div>
    <div class="flex items-center gap-3">
      <div class="flex bg-[#edeae0] p-0.5 rounded text-xs">
        <button
          @click.stop="showAll9 = false"
          :class="!showAll9 ? 'bg-white text-[#141414] font-bold shadow-xs' : 'text-[#4a4a46]'"
          class="px-2.5 py-1 rounded cursor-pointer border-0 transition-all"
        >Kết quả chính</button>
        <button
          @click.stop="showAll9 = true"
          :class="showAll9 ? 'bg-white text-[#141414] font-bold shadow-xs' : 'text-[#4a4a46]'"
          class="px-2.5 py-1 rounded cursor-pointer border-0 transition-all"
        >Tất cả 9 cấu hình</button>
      </div>
      <div class="ed-num">12</div>
    </div>
  </div>
  <div v-if="!showAll9" class="grid grid-cols-12 gap-4 my-auto">
    <div class="col-span-6 ed-card bg-white border-t-4 border-t-[#1d5fd6]">
      <div class="text-xs font-bold uppercase text-[#1d5fd6]">Nhóm cấu hình tiêu biểu (Strict Event · Cohort C)</div>
      <div class="mt-2.5 flex flex-col gap-2 text-xs">
        <div class="flex justify-between items-center p-2 rounded bg-[#f7f5ee]">
          <span><strong>B0 (1-event cap):</strong> 1 TP · 72 FP · 25 FN</span>
          <span class="font-bold text-[#141414]">R 3,85% · F1 2,02%</span>
        </div>
        <div class="flex justify-between items-center p-2 rounded bg-[#f7f5ee]">
          <span><strong>E3_B3_TimeAware:</strong> 5 TP · <span class="text-[#d94f3d] font-bold">1.622 FP</span> · 21 FN</span>
          <span class="font-bold text-[#141414]">R 19,23% · F1 0,60%</span>
        </div>
        <div class="flex justify-between items-center p-2 rounded bg-[#f7f5ee]">
          <span><strong>Primary F0_AND:</strong> 4 TP · <span class="text-[#d94f3d] font-bold">800 FP</span> · 22 FN</span>
          <span class="font-bold text-[#1d5fd6]">R 15,38% · F1 0,96%</span>
        </div>
        <div class="flex justify-between items-center p-2 rounded bg-[#f7f5ee]">
          <span><strong>Secondary F3:</strong> 3 TP · <span class="text-[#d94f3d] font-bold">385 FP</span> · 23 FN</span>
          <span class="font-bold text-[#0d9488]">R 11,54% · F1 1,45%</span>
        </div>
      </div>
    </div>
    <div class="col-span-6 flex flex-col gap-3">
      <div class="ed-card bg-white border-l-4 border-l-[#0d9488]">
        <div class="text-xs font-bold uppercase text-[#0d9488]">Tác dụng lọc của Fusion</div>
        <p class="text-xs text-[#4a4a46] mt-1.5 leading-relaxed">
          So với nhánh chuyển động đơn lẻ (<code class="text-xs">1.622 FP</code>), Primary Fusion giảm FP xuống <strong class="text-[#141414]">800 (−50,7%)</strong> và Secondary F3 giảm xuống <strong class="text-[#141414]">385 (−76,3%)</strong>, nhưng vẫn chưa đủ thấp cho triển khai thực tế.
        </p>
      </div>
      <div class="ed-card bg-[#f7f5ee] border-l-4 border-l-[#6b7280]">
        <div class="text-xs font-bold uppercase text-[#141414]">Kiểm chứng Parity v036 (Tách riêng khỏi v033)</div>
        <p class="text-xs text-[#4a4a46] mt-1 leading-relaxed">
          Khi gỡ giới hạn 1 event/video cho B0 (<code class="text-xs">quiet_frames=30</code>), FP tăng vọt từ <strong>72 → 552 FP</strong> trong khi strict TP vẫn giữ nguyên <strong>1/26</strong>. Số liệu bảng v033 vẫn được giữ nguyên bản.
        </p>
      </div>
    </div>
  </div>
  <div v-else class="my-auto ed-card bg-white p-3">
    <div class="text-xs font-bold uppercase tracking-wider text-[#4a4a46] mb-2">
      Bảng đầy đủ 9 cấu hình khóa trên Independent Cohort C (26 dương · 76 âm = 102 video)
    </div>
    <table class="w-full text-[11px] border-collapse">
      <thead>
        <tr class="border-b-2 border-[#141414] text-left text-[#4a4a46]">
          <th class="py-1">Cấu hình</th>
          <th class="py-1 text-right">TP</th>
          <th class="py-1 text-right">FP</th>
          <th class="py-1 text-right">FN</th>
          <th class="py-1 text-right">Precision</th>
          <th class="py-1 text-right">Recall</th>
          <th class="py-1 text-right">Strict F1</th>
        </tr>
      </thead>
      <tbody>
        <tr v-for="row in metrics.all_9_cohort_c_strict" :key="row.config" class="border-b border-[#edeae0]">
          <td class="py-1 font-semibold text-[#141414]">{{ row.config }}</td>
          <td class="py-1 text-right tabular-nums">{{ row.tp }}</td>
          <td class="py-1 text-right tabular-nums font-bold text-[#d94f3d]">{{ row.fp }}</td>
          <td class="py-1 text-right tabular-nums">{{ row.fn }}</td>
          <td class="py-1 text-right tabular-nums">{{ row.p }}</td>
          <td class="py-1 text-right tabular-nums">{{ row.r }}</td>
          <td class="py-1 text-right tabular-nums font-bold">{{ row.f1 }}</td>
        </tr>
      </tbody>
    </table>
  </div>
  <div class="ed-footer">
    <span>Nguồn: final_eval_aggregated_v033.json · phase_a_corrected_b0_b1_results.json (v036)</span>
    <span>Slide 12 / 15</span>
  </div>
</div>

<script setup>
import { ref } from 'vue'
import metrics from '../data/slides_metrics.json'

const showAll9 = ref(false)
</script>
