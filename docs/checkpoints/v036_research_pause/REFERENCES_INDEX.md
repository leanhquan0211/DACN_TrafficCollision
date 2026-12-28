# References Index (Verified Project Sources Only)

> Every citation, DOI, arXiv link, and URL below is taken directly from [reference/LITERATURE_REVIEW.md](../../../reference/LITERATURE_REVIEW.md) and verified configs. No unverified citations added.

---

## 1. Object Detection & Multi-Object Tracking
1. **YOLOv8 (Ultralytics):** Official documentation & API (`ultralytics==8.4.178`).
   - URL: https://docs.ultralytics.com/models/yolov8/
   - Fine-tuning & Train API: https://docs.ultralytics.com/guides/finetuning-guide/ , https://docs.ultralytics.com/modes/train/
2. **S05 — ByteTrack: Multi-Object Tracking by Associating Every Detection Box.** Yifu Zhang et al., ECCV 2022.
   - arXiv: https://arxiv.org/abs/2110.06864
3. **S06 — BoT-SORT: Robust Associations Multi-Pedestrian Tracking.** Nir Aharon, Roy Orfaig, Ben-Zion Bobrovsky, 2022 *(reference backup tracker, not deployed)*.
   - arXiv: https://arxiv.org/abs/2206.14651
4. **S02/S03 — YOLOv10: Real-Time End-to-End Object Detection.** Wang et al., 2024 *(reference only, not deployed)*.
   - Repo: https://github.com/THU-MIG/yolov10

## 2. Traffic Accident Detection, Motion Features & Temporal Learning
5. **S12 — Real-time traffic accident detection using YOLOv8.** Huy Minh et al., 2025.
   - DOI: https://doi.org/10.1016/j.trpro.2025.03.135
6. **R26 — TP-YOLOv8: a lightweight and accurate model for traffic accident recognition.** Ning, Zhang, Li, Wu, Shi, *Journal of Supercomputing*, 2025.
   - PDF: https://zhangtianze.com/mypublications/Thesis/TPYOLOv8.pdf
   - DOI: https://doi.org/10.1007/s11227-025-07129-6
7. **R19 — Surveillance-based Spatial Temporal Traffic Accident Detection: A novel Dataset and tailored Algorithm (STTAD).** Sixuan Xu et al., ITSC 2025.
   - PDF: https://dsg.tuwien.ac.at/team/snastic/publications/ITSC25_0424_FI.pdf
   - Repo: https://github.com/ZTR02/STTAD
8. **R20 — Computer Vision-based Accident Detection in Traffic Surveillance.** Earnest Paul Ijjina et al., 2019.
   - Paper: https://arxiv.org/html/1911.10037v1
9. **R21 — Real-Time Accident Detection in Traffic Surveillance Using Deep Learning.** Hadi Ghahremannezhad, Hang Shi, Chengjun Liu, 2022.
   - Paper: https://arxiv.org/html/2208.06461v1
   - Repo: https://github.com/hadign20/AccidentDetection
10. **S13 — Surveillance Video-Based Traffic Accident Detection Using Transformer Architecture.** Tanu Singh, Pranamesh Chakraborty, Long T. Truong, 2025 *(comparison reference, not deployed)*.
    - Paper: https://arxiv.org/html/2512.11350v1
11. **S14 — AcciDetect: A graph-recurrent framework for detecting road accidents from video sequences.** Akber et al., 2026 *(comparison reference, not deployed)*.
    - Abstract: https://research.polsl.pl/en/publications/accidetect-a-graph-recurrent-framework-for-detecting-road-acciden/
12. **S07/S08 — Real-time Traffic Accident Anticipation with Feature Reuse (RARE).** Inpyo Song, Jangwon Lee, ICIP 2025 *(anticipation reference)*.
    - Paper: https://arxiv.org/html/2505.17449v1
    - Repo: https://github.com/Songinpyo/RARE-ICIP2025

## 3. Datasets Used
13. **R25 — ACCIDENT: A Benchmark Dataset for Vehicle Accident Detection from Traffic Surveillance Videos.** Lukas Picek, Michal Čermák, Marek Hanzl, Vojtěch Čermák, 2026.
    - arXiv: https://arxiv.org/abs/2604.09819
    - Repo: https://github.com/accidentbench/ACCIDENT
    - Kaggle v9: https://www.kaggle.com/datasets/picekl/accident/versions/9
14. **R22 — TAD: A Large-Scale Benchmark for Traffic Accidents Detection From Video Surveillance.** Xu et al., 2022/2025.
    - arXiv: https://arxiv.org/abs/2209.12386
    - Repo: https://github.com/UnicomAI/UnicomBenchmark/tree/main/TADBench
15. **S16 — CADP: A Novel Dataset for CCTV Traffic Camera based Accident Analysis.** Shah et al., 2018.
    - Project page: https://ankitshah009.github.io/accident_forecasting_traffic_camera.html
    - Repo: https://github.com/ankitshah009/CarCrash_forecasting_and_detection
16. **UA-DETRAC** *(local sequences & XML annotations under `data_raw/ua_detrac/`)* — used for dense normal-traffic evaluation (`v033`) and screened for `E4` negative expansion (`e4_ua_detrac_screening.json`).
