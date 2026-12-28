<div class="ed-slide justify-between">
  <div class="ed-vertical-tag">PHÂN TÍCH LỖI</div>
  <div class="ed-header">
    <div>
      <div class="ed-kicker">05 · Phân tích và hiệu năng</div>
      <h2 class="ed-title">Nguồn gốc False Positive trên Cohort C &amp; Giới hạn quan sát</h2>
    </div>
    <div class="ed-num">13</div>
  </div>
  <div class="grid grid-cols-12 gap-4 my-auto items-center">
    <div class="col-span-7 flex flex-col gap-3">
      <InteractiveBarChart
        title="Phân bố nguồn False Positive trên Cohort C (số event FP)"
        :items="metrics.fp_sources_cohort_c"
        labelKey="config"
        :series="[
          { key: 'detrac', label: 'UA-DETRAC (giao thông đông)', color: '#d94f3d' },
          { key: 'tad', label: 'TAD Negative', color: '#6b7280' },
          { key: 'pos', label: 'Ngoài cửa sổ clip dương', color: '#18a558' }
        ]"
        unit=" FP"
        :maxVal="1650"
      />
      <div class="grid grid-cols-2 gap-3 text-xs">
        <div class="ed-card bg-white border-l-4 border-l-[#d94f3d] py-2">
          <strong class="text-[#d94f3d]">94,74%</strong> video-level FA của B0 trên negative Cohort C; UA-DETRAC chiếm phần lớn FP chuỗi thời gian.
        </div>
        <div class="ed-card bg-white border-l-4 border-l-[#0d9488] py-2">
          <strong class="text-[#141414]">96,4%</strong> cảnh báo âm của TimeAware đến từ các cặp <code class="text-xs">pair_id</code> rời rạc khác nhau.
        </div>
      </div>
    </div>
    <div class="col-span-5 flex flex-col gap-2.5">
      <div class="ed-card p-2 bg-white">
        <img src="../assets/images/batch1_spot_check.jpg" class="w-full h-44 object-cover rounded" alt="Minh họa tình huống giao thông đông gây báo giả" />
        <div class="text-[11px] text-[#7a7870] mt-1 flex justify-between">
          <span>Kiểm tra trực quan cảnh giao thông đông</span>
          <span>Phân tích v034</span>
        </div>
      </div>
      <div class="ed-card bg-[#f7f5ee] text-[11px] text-[#4a4a46] py-2">
        <strong>Thận trọng khoa học:</strong> Đầu ra E3 hiện lưu ở mức cặp/event nên chưa đủ bằng chứng từng frame cho toàn bộ trường hợp biên.
      </div>
    </div>
  </div>
  <div class="ed-footer">
    <span>Nguồn: v034 Post-Evaluation Failure Analysis · slides_metrics.json (fp_sources_cohort_c)</span>
    <span>Slide 13 / 15</span>
  </div>
</div>

<script setup>
import metrics from '../data/slides_metrics.json'
</script>
