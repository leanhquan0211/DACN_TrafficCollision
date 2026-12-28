<template>
  <div class="w-full">
    <div class="grid grid-cols-5 gap-2.5">
      <div
        v-for="(step, idx) in steps"
        :key="step.tag"
        @mouseenter="activeIdx = idx"
        @click="activeIdx = idx"
        :class="[
          'p-2.5 rounded cursor-pointer transition-all border',
          activeIdx === idx
            ? 'bg-[#141414] text-white border-[#141414]'
            : 'bg-white text-[#141414] border-[#dcd8cc] hover:border-[#141414]'
        ]"
      >
        <div class="text-[10px] font-bold uppercase tracking-wider opacity-70">{{ step.tag }}</div>
        <div class="text-xs font-bold mt-1 leading-snug">{{ step.title }}</div>
        <div class="text-[11px] opacity-80 mt-1">{{ step.metric }}</div>
      </div>
    </div>
    <div class="mt-2.5 ed-card bg-white text-xs text-[#141414]">
      <strong>{{ steps[activeIdx].title }}:</strong> {{ steps[activeIdx].detail }}
    </div>
  </div>
</template>

<script setup>
import { ref } from 'vue'

const activeIdx = ref(3)
const steps = [
  {
    tag: 'Bước 01',
    title: 'Dữ liệu công khai',
    metric: '4 bộ dữ liệu',
    detail: 'ACCIDENT (va chạm CCTV), TAD (cao tốc va chạm/bình thường), UA-DETRAC (đông xe), CADP (001407 GT).',
  },
  {
    tag: 'Bước 02',
    title: 'Cách ly v009',
    metric: 'Khóa theo nhóm nguồn',
    detail: 'Loại bỏ camera trùng lặp và tách biệt nghiêm ngặt theo source_group trước khi huấn luyện.',
  },
  {
    tag: 'Bước 03',
    title: 'Blind GT Review',
    metric: 'Con người kiểm định',
    detail: 'Người gán nhãn tự rà soát video không xem dự đoán mô hình để chốt khung hình va chạm thật.',
  },
  {
    tag: 'Bước 04',
    title: 'Hiệu chỉnh Eligibility',
    metric: '4 nhóm phạm vi',
    detail: 'Tách va chạm ô tô–ô tô quan sát được khỏi clip chỉ có hậu quả (aftermath), giao thông thường và ngoài phạm vi.',
  },
  {
    tag: 'Bước 05',
    title: 'Khóa tập đánh giá v033',
    metric: '408 video duy nhất',
    detail: 'Đóng băng 408 video qua các Cohort B, C, E, F và chạy cùng lúc 9 cấu hình khóa trên Kaggle T4.',
  },
]
</script>
