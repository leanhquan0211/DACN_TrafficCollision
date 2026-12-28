<template>
  <div class="w-full">
    <div class="grid grid-cols-12 gap-2.5 items-stretch">
      <!-- Shared Video Input -->
      <div
        @mouseenter="hoverId = 'input'"
        @mouseleave="hoverId = null"
        @click="toggleLock('input')"
        :class="nodeClass('input', 'border-[#141414] bg-white')"
        class="col-span-2 flex flex-col justify-center text-center p-2.5 rounded border-2 cursor-pointer transition-all"
      >
        <div class="text-[10px] font-bold uppercase tracking-wider text-[#7a7870]">Dùng chung</div>
        <div class="font-extrabold text-sm mt-0.5">Video CCTV</div>
        <div class="text-[10px] text-[#4a4a46] mt-0.5">Luồng MP4</div>
      </div>

      <!-- Parallel Branches -->
      <div class="col-span-5 flex flex-col gap-2">
        <!-- Branch 1: Appearance -->
        <div class="p-2 rounded border border-[#1d5fd6]/40 bg-[#1d5fd6]/5">
          <div class="text-[10px] font-bold uppercase tracking-wider text-[#1d5fd6] mb-1">
            Nhánh 1 · Appearance Branch
          </div>
          <div class="grid grid-cols-2 gap-2">
            <div
              v-for="id in ['b0', 'b1']"
              :key="id"
              @mouseenter="hoverId = id"
              @mouseleave="hoverId = null"
              @click="toggleLock(id)"
              :class="nodeClass(id, 'border-[#1d5fd6]/50 bg-white')"
              class="p-2 rounded border cursor-pointer transition-all"
            >
              <div class="text-[11px] font-bold text-[#141414]">{{ info[id].title }}</div>
              <div class="text-[10px] text-[#4a4a46]">{{ info[id].short }}</div>
            </div>
          </div>
        </div>

        <!-- Branch 2: Motion -->
        <div class="p-2 rounded border border-[#0d9488]/40 bg-[#0d9488]/5">
          <div class="text-[10px] font-bold uppercase tracking-wider text-[#0d9488] mb-1">
            Nhánh 2 · Motion Branch (T0 &amp; B3 song song, không nối tiếp)
          </div>
          <div class="grid grid-cols-3 gap-1.5">
            <div
              v-for="id in ['b2', 't0', 'b3']"
              :key="id"
              @mouseenter="hoverId = id"
              @mouseleave="hoverId = null"
              @click="toggleLock(id)"
              :class="nodeClass(id, 'border-[#0d9488]/50 bg-white')"
              class="p-1.5 rounded border cursor-pointer transition-all"
            >
              <div class="text-[10.5px] font-bold text-[#141414] leading-tight">{{ info[id].title }}</div>
              <div class="text-[9.5px] text-[#4a4a46] mt-0.5 leading-tight">{{ info[id].short }}</div>
            </div>
          </div>
        </div>
      </div>

      <!-- Two Independent Fusion Paths -->
      <div class="col-span-3 flex flex-col gap-2 justify-center">
        <div
          @mouseenter="hoverId = 'primary'"
          @mouseleave="hoverId = null"
          @click="toggleLock('primary')"
          :class="nodeClass('primary', 'border-[#1d5fd6] bg-white')"
          class="p-2.5 rounded border-l-4 border cursor-pointer transition-all"
        >
          <div class="text-[10px] font-bold uppercase text-[#1d5fd6]">Phương án chính (Primary)</div>
          <div class="text-[11px] font-bold mt-0.5">B1 + B3-GRU → F0 AND</div>
          <div class="text-[10px] text-[#4a4a46]">Event Decision → Cảnh báo</div>
        </div>

        <div
          @mouseenter="hoverId = 'secondary'"
          @mouseleave="hoverId = null"
          @click="toggleLock('secondary')"
          :class="nodeClass('secondary', 'border-[#0d9488] bg-white')"
          class="p-2.5 rounded border-l-4 border cursor-pointer transition-all"
        >
          <div class="text-[10px] font-bold uppercase text-[#0d9488]">Đối chứng (Secondary)</div>
          <div class="text-[11px] font-bold mt-0.5">B0/B1 + T0-last → F3 Logistic</div>
          <div class="text-[10px] text-[#4a4a46]">Event Decision → Cảnh báo</div>
        </div>
      </div>

      <!-- Outputs & External Evaluation -->
      <div class="col-span-2 flex flex-col gap-2 justify-center">
        <div
          @mouseenter="hoverId = 'outputs'"
          @mouseleave="hoverId = null"
          @click="toggleLock('outputs')"
          :class="nodeClass('outputs', 'border-[#18a558] bg-white')"
          class="p-2 rounded border cursor-pointer transition-all"
        >
          <div class="text-[10px] font-bold uppercase text-[#18a558]">Đầu ra</div>
          <div class="text-[10.5px] font-semibold mt-0.5">Alerts &amp; Evidence</div>
        </div>
        <div
          @mouseenter="hoverId = 'eval'"
          @mouseleave="hoverId = null"
          @click="toggleLock('eval')"
          :class="nodeClass('eval', 'border-[#6b7280] bg-[#f7f5ee]')"
          class="p-2 rounded border border-dashed cursor-pointer transition-all"
        >
          <div class="text-[10px] font-bold uppercase text-[#4a4a46]">Đánh giá ngoài</div>
          <div class="text-[10.5px] font-semibold mt-0.5">Evaluation Metrics</div>
        </div>
      </div>
    </div>

    <!-- Fixed-height Detail Box (never shifts layout) -->
    <div class="mt-2.5 ed-card bg-white h-14 flex items-center justify-between">
      <div class="text-xs leading-snug">
        <span class="font-bold uppercase tracking-wider px-1.5 py-0.5 rounded bg-[#edeae0] mr-2 text-[10.5px]">
          {{ active.title }}
        </span>
        <span class="text-[#141414]"><strong>Vai trò:</strong> {{ active.role }} · </span>
        <span class="text-[#4a4a46]"><strong>In:</strong> {{ active.input }} → <strong>Out:</strong> {{ active.output }}</span>
      </div>
      <div class="text-[10px] text-[#7a7870] whitespace-nowrap ml-2">
        {{ lockedId ? 'Đã ghim (click lại để bỏ)' : 'Rê chuột / click để xem' }}
      </div>
    </div>
  </div>
</template>

<script setup>
import { computed, ref } from 'vue'

const hoverId = ref(null)
const lockedId = ref(null)

function toggleLock(id) {
  lockedId.value = lockedId.value === id ? null : id
}

const info = {
  input: { title: 'Video CCTV', role: 'Nguồn đầu vào dùng chung cho cả 2 nhánh', input: 'MP4 stream', output: 'Frames + PTS' },
  b0: { title: 'B0 · YOLOv8s', role: 'Phát hiện vùng dấu hiệu tai nạn', input: 'Frame 960×960', output: 'Bbox + conf' },
  b1: { title: 'B1 · Temporal Filter', role: 'Lọc 3-of-5 & EMA giảm nhiễu chớp', input: 'B0 scores', output: 'b1_on + EMA' },
  b2: { title: 'B2 · YOLO + ByteTrack', role: 'Theo dõi xe, chọn cặp & trích 20 đặc trưng', input: 'Frame 640×640', output: 'Tracks + 20 features + rule score' },
  t0: { title: 'T0-last / T0-agg (MLP)', role: 'Nhánh học tĩnh/tổng hợp đối chứng', input: '21 hoặc 67 features', output: 'Pair score' },
  b3: { title: 'B3-GRU / TimeAware', role: 'Học diễn biến chuỗi cặp xe theo thời gian', input: '8×21 hoặc 16×14', output: 'Pair score' },
  primary: { title: 'Primary · F0 AND', role: 'Cổng AND giữa B1 và B3-GRU ≥ 0,60', input: 'B1 + B3-GRU', output: 'Alerts + Evidence' },
  secondary: { title: 'Secondary · F3 Logistic', role: 'Kết hợp tuyến tính Appearance + T0-last ≥ 0,70', input: 'B0/B1 + T0-last', output: 'Alerts + Evidence' },
  outputs: { title: 'Đầu ra hệ thống', role: 'Sinh cảnh báo va chạm & ảnh/clip minh chứng', input: 'Event Dedup FSM', output: 'Alerts + Evidence' },
  eval: { title: 'Evaluation (Ngoài mạng)', role: 'Chấm điểm predictions theo Strict Window & Video-level', input: 'Predictions + GT', output: 'TP, FP, FN, FP/hr' },
}

const active = computed(() => info[lockedId.value || hoverId.value || 'primary'])

function nodeClass(id, base) {
  const cur = lockedId.value || hoverId.value
  if (cur === id) return 'border-[#141414] bg-[#141414]/5 ring-2 ring-[#141414]/40'
  return base
}
</script>
