<div class="ed-slide justify-between">
  <div class="ed-vertical-tag">KIẾN TRÚC HỆ THỐNG</div>
  <div class="ed-header">
    <div>
      <div class="ed-kicker">02 · Kiến trúc và dữ liệu</div>
      <h2 class="ed-title">Kiến trúc hai nhánh song song &amp; Hai đường Fusion độc lập</h2>
    </div>
    <div class="ed-num">03</div>
  </div>
  <div class="my-auto">
    <PipelineDiagram />
  </div>
  <div class="grid grid-cols-3 gap-3 text-xs">
    <div class="ed-card bg-white py-2">
      <strong class="text-[#1d5fd6]">Nhánh Ngoại hình:</strong> B0 (YOLOv8s) + B1 (lọc 3-trong-5 / EMA) đọc trực tiếp vùng va chạm.
    </div>
    <div class="ed-card bg-white py-2">
      <strong class="text-[#0d9488]">Nhánh Chuyển động:</strong> B2 (ByteTrack) tách cặp xe → T0/B3 học chuỗi nhân quả.
    </div>
    <div class="ed-card bg-white py-2">
      <strong class="text-[#141414]">Hai đường Fusion:</strong> Primary (<code class="text-xs">F0 AND</code>) và Secondary (<code class="text-xs">F3 Logistic</code>) cùng đi qua Evaluation.
    </div>
  </div>
  <div class="ed-footer">
    <span>Nguồn: src/pipeline/ · configs/fusion_calibration/ · Chỉ mô tả pipeline nghiên cứu B0–E3</span>
    <span>Slide 03 / 15</span>
  </div>
</div>
