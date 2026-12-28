<template>
  <div class="ed-card bg-white">
    <div class="flex items-center justify-between mb-2">
      <div class="text-xs font-bold uppercase tracking-wider text-[#4a4a46]">
        Minh họa Strict Event Protocol (Cửa sổ +0,50 s từ Impact)
      </div>
      <div class="text-xs font-bold" :class="statusColor">{{ statusLabel }}</div>
    </div>

    <div class="grid grid-cols-12 gap-1 text-center relative py-1">
      <div class="col-span-5 py-2 px-2 rounded bg-[#edeae0] text-[#4a4a46] text-[11px] font-semibold">
        Early Alert (&lt; t_impact) → unknown / FN
      </div>
      <div class="col-span-3 py-2 px-2 rounded bg-[#18a558] text-white text-[11px] font-bold">
        [t_impact, +0,50s] → TP
      </div>
      <div class="col-span-4 py-2 px-2 rounded bg-[#f7d7d2] text-[#d94f3d] text-[11px] font-semibold">
        Late Alert (&gt; +0,50s) → FN
      </div>
    </div>

    <!-- Interactive Alert Marker Slider -->
    <div class="mt-2 flex items-center gap-3">
      <span class="text-[11px] font-semibold text-[#4a4a46] whitespace-nowrap">Kéo mốc Alert Onset:</span>
      <input
        v-model.number="alertPos"
        type="range"
        min="0"
        max="100"
        @click.stop
        class="flex-1 cursor-pointer accent-[#1d5fd6]"
      />
      <span class="text-xs font-mono font-bold w-24 text-right">{{ offsetText }}</span>
    </div>
    <div class="text-[10.5px] text-[#7a7870] mt-0.5">
      Minh họa trực quan quy tắc chấm onset; không thay thế thuật toán ghép sự kiện thực tế.
    </div>
  </div>
</template>

<script setup>
import { computed, ref } from 'vue'

const alertPos = ref(52)

const offsetSeconds = computed(() => ((alertPos.value - 42) / 25) * 0.5)
const offsetText = computed(() => {
  const v = offsetSeconds.value
  return (v >= 0 ? '+' : '') + v.toFixed(2) + ' s'
})

const statusLabel = computed(() => {
  const v = offsetSeconds.value
  if (v < 0) return 'Early Alert (Không tính TP)'
  if (v <= 0.5) return 'On-Time Alert (Hợp lệ → TP)'
  return 'Late Alert (Bỏ sót → FN)'
})

const statusColor = computed(() => {
  const v = offsetSeconds.value
  if (v < 0) return 'text-[#4a4a46]'
  if (v <= 0.5) return 'text-[#18a558]'
  return 'text-[#d94f3d]'
})
</script>
