<template>
  <div class="ed-card bg-white">
    <div class="flex items-center justify-between gap-2 mb-2.5">
      <div class="text-xs font-bold uppercase tracking-wider text-[#4a4a46]">{{ title }}</div>
      <div class="flex flex-wrap gap-3 text-[11px]">
        <button
          v-for="s in series"
          :key="s.key"
          @click="toggleSeries(s.key)"
          class="flex items-center gap-1.5 cursor-pointer bg-transparent border-0 p-0"
          :style="{ opacity: hidden[s.key] ? 0.35 : 1 }"
        >
          <span class="inline-block w-2.5 h-2.5 rounded-xs" :style="{ background: s.color }"></span>
          <span class="text-[#141414] font-semibold">{{ s.label }}</span>
        </button>
      </div>
    </div>

    <div class="flex flex-col gap-2">
      <div
        v-for="(row, rIdx) in items"
        :key="row[labelKey]"
        @mouseenter="hoverRow = rIdx"
        @mouseleave="hoverRow = null"
        class="grid grid-cols-12 gap-2 items-center py-0.5 rounded transition-colors"
        :class="hoverRow === rIdx ? 'bg-[#f7f5ee]' : ''"
      >
        <div class="col-span-4 text-[11px] font-semibold text-[#141414] truncate pr-1" :title="row[labelKey]">
          {{ row[labelKey] }}
        </div>
        <div class="col-span-8 flex flex-col gap-1">
          <div v-for="s in visibleSeries" :key="s.key" class="flex items-center gap-2">
            <div class="flex-1 h-3.5 bg-[#edeae0] rounded-sm overflow-hidden">
              <div
                class="h-full rounded-sm transition-all duration-300"
                :style="{ width: barPct(row[s.key]) + '%', background: s.color }"
              ></div>
            </div>
            <div class="w-16 text-right text-[11px] font-bold text-[#141414] tabular-nums">
              {{ row[s.key] }}{{ unit }}
            </div>
          </div>
        </div>
      </div>
    </div>

    <div class="mt-2 pt-1.5 border-t border-[#edeae0] text-[10.5px] text-[#7a7870] flex justify-between">
      <span>Nhấn vào chú thích màu để ẩn/hiện chuỗi số liệu</span>
      <span v-if="hoverRow !== null" class="text-[#141414] font-semibold">
        {{ items[hoverRow][labelKey] }}
      </span>
    </div>
  </div>
</template>

<script setup>
import { computed, reactive, ref } from 'vue'

const props = defineProps({
  title: { type: String, required: true },
  items: { type: Array, required: true },
  labelKey: { type: String, default: 'config' },
  series: { type: Array, required: true },
  unit: { type: String, default: '' },
  maxVal: { type: Number, default: 0 },
})

const hidden = reactive({})
const hoverRow = ref(null)

function toggleSeries(k) {
  hidden[k] = !hidden[k]
}

const visibleSeries = computed(() => props.series.filter((s) => !hidden[s.key]))

const yMax = computed(() => {
  if (props.maxVal > 0) return props.maxVal
  let m = 1
  for (const row of props.items) {
    for (const s of visibleSeries.value) {
      m = Math.max(m, Number(row[s.key] || 0))
    }
  }
  return m * 1.08
})

function barPct(val) {
  const v = Number(val || 0)
  return Math.max(1.5, Math.min(100, (v / yMax.value) * 100))
}
</script>
