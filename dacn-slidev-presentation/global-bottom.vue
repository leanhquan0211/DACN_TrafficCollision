<template>
  <!-- Minimal bottom-right page indicator + Prev/Next -->
  <div class="fixed bottom-2.5 right-4 z-40 flex items-center gap-1.5 text-[11px] font-mono text-[#7a7870] select-none">
    <button
      @click.stop="prev()"
      :disabled="$nav.currentPage <= 1"
      class="px-1 py-0.5 rounded hover:bg-[#edeae0] disabled:opacity-30 cursor-pointer bg-transparent border-0 text-[#4a4a46]"
      title="Trang trước"
    >
      ‹
    </button>
    <button
      @click.stop="menuOpen = !menuOpen"
      class="px-1.5 py-0.5 rounded hover:bg-[#edeae0] cursor-pointer bg-transparent border-0 font-bold text-[#141414]"
      title="Mở danh sách slide"
    >
      {{ String($nav.currentPage).padStart(2, '0') }} / {{ String($nav.total).padStart(2, '0') }}
    </button>
    <button
      @click.stop="next()"
      :disabled="$nav.currentPage >= $nav.total"
      class="px-1 py-0.5 rounded hover:bg-[#edeae0] disabled:opacity-30 cursor-pointer bg-transparent border-0 text-[#4a4a46]"
      title="Trang tiếp"
    >
      ›
    </button>
  </div>

  <!-- On-demand Slide Switcher Modal (Closed by default) -->
  <div
    v-if="menuOpen"
    @click.self="menuOpen = false"
    class="fixed inset-0 z-50 bg-black/20 flex items-end justify-end p-8"
  >
    <div class="bg-white border border-[#dcd8cc] rounded-lg shadow-lg w-80 max-h-[75vh] overflow-y-auto p-3">
      <div class="flex items-center justify-between pb-2 mb-2 border-b border-[#edeae0]">
        <span class="text-xs font-bold uppercase tracking-wider text-[#4a4a46]">Danh sách 15 Slide</span>
        <button @click="menuOpen = false" class="text-xs text-[#7a7870] hover:text-[#141414] bg-transparent border-0 cursor-pointer">✕</button>
      </div>
      <div class="flex flex-col gap-1">
        <button
          v-for="(t, idx) in slideTitles"
          :key="idx"
          @click="goToSlide(idx + 1)"
          class="text-left text-xs px-2.5 py-1.5 rounded cursor-pointer border-0 transition-colors"
          :class="$nav.currentPage === idx + 1 ? 'bg-[#141414] text-white font-bold' : 'bg-transparent text-[#141414] hover:bg-[#f7f5ee]'"
        >
          {{ t }}
        </button>
      </div>
    </div>
  </div>
</template>

<script setup>
import { onMounted, onUnmounted, ref } from 'vue'
import { useNav } from '@slidev/client'

const { currentPage, total, prev, next, go } = useNav()
const menuOpen = ref(false)

const slideTitles = [
  '01 · Trang bìa',
  '02 · Bài toán & Mục tiêu',
  '03 · Kiến trúc tổng thể',
  '04 · Dataset & Chuẩn bị dữ liệu',
  '05 · B0: Appearance Detection',
  '06 · B1 & B2: Lọc & Chuyển động',
  '07 · T0 & B3: Học đặc trưng',
  '08 · Quá trình huấn luyện E0–E3',
  '09 · Temporal Ablation',
  '10 · Fusion & Kết quả Dev',
  '11 · Phương pháp đánh giá cuối',
  '12 · Kết quả Final Evaluation',
  '13 · Phân tích nguyên nhân lỗi',
  '14 · Hiệu năng hệ thống',
  '15 · Tổng kết nghiên cứu',
]

function goToSlide(n) {
  go(n)
  menuOpen.value = false
}

function onKeyDown(e) {
  if (e.key === 'Escape' && menuOpen.value) {
    menuOpen.value = false
  }
}

onMounted(() => window.addEventListener('keydown', onKeyDown))
onUnmounted(() => window.removeEventListener('keydown', onKeyDown))
</script>
