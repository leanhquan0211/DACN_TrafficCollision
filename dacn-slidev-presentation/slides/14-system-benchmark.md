<div class="ed-slide justify-between">
  <div class="ed-vertical-tag">HIỆU NĂNG HỆ THỐNG</div>
  <div class="ed-header">
    <div>
      <div class="ed-kicker">05 · Phân tích và hiệu năng</div>
      <h2 class="ed-title">Benchmark tốc độ &amp; VRAM trên RTX 3050 Ti Laptop GPU</h2>
    </div>
    <div class="ed-num">14</div>
  </div>
  <div class="grid grid-cols-12 gap-5 my-auto items-center">
    <div class="col-span-7 flex flex-col gap-3">
      <InteractiveBarChart
        title="Thông lượng đơn luồng từng tầng (FPS · 755 frame / 5 video)"
        :items="metrics.benchmark_fps"
        labelKey="stage"
        :series="[{ key: 'fps', label: 'Tốc độ xử lý (FPS)', color: '#1d5fd6' }]"
        unit=" FPS"
        :maxVal="45"
      />
      <div class="ed-card bg-white flex items-center justify-between text-xs py-2">
        <span class="text-[#4a4a46]">Mốc tham chiếu thời gian thực CCTV:</span>
        <div class="flex gap-3 font-bold">
          <span class="text-[#0d9488]">25 FPS (PAL CCTV)</span>
          <span class="text-[#18a558]">30 FPS (NTSC/HD)</span>
          <span class="text-[#d94f3d]">Fusion: 20,65 FPS</span>
        </div>
      </div>
    </div>
    <div class="col-span-5 flex flex-col gap-3">
      <div class="ed-card bg-white">
        <div class="text-xs font-bold uppercase tracking-wider text-[#4a4a46]">Thông số đo thực tế (v026)</div>
        <div class="grid grid-cols-2 gap-2.5 mt-2">
          <div><div class="text-lg font-extrabold text-[#141414]">44,41 ms</div><div class="text-[11px] text-[#7a7870]">Độ trễ p50 (Fusion)</div></div>
          <div><div class="text-lg font-extrabold text-[#141414]">60,07 ms</div><div class="text-[11px] text-[#7a7870]">Độ trễ p95 (Fusion)</div></div>
          <div><div class="text-lg font-extrabold text-[#1d5fd6]">1.057,8 MB</div><div class="text-[11px] text-[#7a7870]">CUDA Process VRAM</div></div>
          <div><div class="text-lg font-extrabold text-[#0d9488]">9,69 FPS</div><div class="text-[11px] text-[#7a7870]">Mỗi luồng (2-stream: 19,38 agg)</div></div>
        </div>
      </div>
      <div class="ed-card bg-white">
        <div class="flex justify-between items-center text-xs font-bold text-[#141414]">
          <span>Mô phỏng so sánh với camera đầu vào</span>
          <span class="text-[#1d5fd6]">{{ camFps }} FPS</span>
        </div>
        <input
          type="range"
          min="10"
          max="30"
          step="5"
          v-model.number="camFps"
          @click.stop
          class="w-full mt-2 accent-[#1d5fd6] cursor-pointer"
        />
        <div class="text-[11px] mt-1.5" :class="20.65 >= camFps ? 'text-[#18a558] font-semibold' : 'text-[#d94f3d] font-semibold'">
          {{ 20.65 >= camFps
            ? `Đạt real-time ở ${camFps} FPS (Primary Fusion 20,65 FPS ≥ ${camFps} FPS).`
            : `Chưa đạt real-time ở ${camFps} FPS (Primary Fusion 20,65 FPS < ${camFps} FPS; cần xử lý 2 luồng 10 FPS hoặc giảm bước suy luận).`
          }}
        </div>
      </div>
    </div>
  </div>
  <div class="ed-footer">
    <span>Nguồn: v026 system_performance_benchmark (NVIDIA GeForce RTX 3050 Ti Laptop GPU)</span>
    <span>Slide 14 / 15</span>
  </div>
</div>

<script setup>
import { ref } from 'vue'
import metrics from '../data/slides_metrics.json'

const camFps = ref(25)
</script>
