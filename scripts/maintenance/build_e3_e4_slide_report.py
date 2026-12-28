"""Build a source-bound E3/E4 slide PDF; no ML, video decoding, or experiment execution.

Draft files and browser state must be outside OneDrive. Publication is a separate,
exclusive-write operation after visual review. Dependencies live in user scratch.
"""
from __future__ import annotations

import argparse
import asyncio
import base64
import hashlib
import html
import json
import os
from pathlib import Path
import sys
from datetime import datetime, timezone, timedelta

ROOT = Path(__file__).resolve().parents[2]
SCRATCH = Path(os.environ['LOCALAPPDATA']) / 'DACN_E4_execution/slide_report_tools'
sys.path.insert(0, str(SCRATCH / 'python'))

FILES = {
    'S01': 'docs/SLIDE_NGHIEN_CUU_B0_E3.pdf',
    'S02': 'dacn-slidev-presentation/data/slides_metrics.json',
    'S03': 'outputs/shared_evaluations/v024_phase1_and_temporal_ablation/phase1_and_ablation_report.json',
    'S04': 'outputs/shared_evaluations/v025_e3_event_calibration_fusion/e3_event_calibration_fusion_report.json',
    'S05': 'outputs/final_evaluation/v033_locked_final_results/final_eval_aggregated_v033.json',
    'S06': 'outputs/shared_evaluations/v053_e4_locked_context_final/final_comparison_report.json',
    'S07': 'outputs/shared_evaluations/v026_formal_system_benchmark/formal_system_benchmark.json',
    'S08': 'outputs/shared_evaluations/v126_feature_clock_repair_and_evaluation/dataset_and_screening_scope_summary.json',
    'S09': 'outputs/shared_evaluations/v122_linear_spatial_cached_continuation/actual_epoch_and_checkpoint_audit.json',
    'S10': 'outputs/shared_evaluations/v126_feature_clock_repair_and_evaluation/verified_feature_clock_root_cause_summary.json',
    'S11': 'outputs/shared_evaluations/v126_feature_clock_repair_and_evaluation/verified_full_validation_and_lock.json',
    'S12': 'outputs/shared_evaluations/v126_feature_clock_repair_and_evaluation/kaggle_outputs/results/study/final/final_report.json',
    'S13': 'outputs/shared_evaluations/v127_temporal_spatial_context_fusion/kaggle_outputs/results/study/final/final_report.json',
    'S14': 'outputs/shared_evaluations/v127_temporal_spatial_context_fusion/comparison_with_previous_runs.json',
    'S15': 'outputs/shared_evaluations/v127_temporal_spatial_context_fusion/report_provenance_addendum.json',
    'S16': 'outputs/shared_evaluations/v127_temporal_spatial_context_fusion/observed_error_and_limit_analysis.json',
    'S17': 'outputs/data_audits/v037_e4_screening_and_split/visual_screening_decisions.json',
    'S18': 'src/expanded_event_evaluator.py',
    'S19': 'WORKLOG.md',
    'S20': 'README.md',
}

def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def esc(s):
    return html.escape(str(s))

def num(v, digits=2):
    return f'{v:,.{digits}f}'.replace(',', '_').replace('.', ',').replace('_', '.')

def integer(v):
    return f'{int(v):,}'.replace(',', '.')

def pct(v):
    return num(100 * v)

def table(headers, rows, cls=''):
    return '<table class="' + cls + '"><thead><tr>' + ''.join('<th>'+esc(x)+'</th>' for x in headers) + '</tr></thead><tbody>' + ''.join('<tr>'+''.join('<td>'+str(x)+'</td>' for x in row)+'</tr>' for row in rows) + '</tbody></table>'

def card(kicker, title, body, cls=''):
    return f'<article class="card {cls}"><div class="kicker">{kicker}</div><h3>{title}</h3><div class="card-body">{body}</div></article>'

def bullets(items):
    return '<ul>'+''.join('<li>'+s+'</li>' for s in items)+'</ul>'

def grid(*items, columns=2):
    return f'<div class="grid c{columns}">'+''.join(items)+'</div>'

def metric(label, value, detail, cls=''):
    return f'<div class="metric {cls}"><div class="kicker">{label}</div><div class="big">{value}</div><p>{detail}</p></div>'

def image(name, caption):
    p=ROOT/'dacn-slidev-presentation/assets/images'/name
    mime='image/png' if p.suffix=='.png' else 'image/jpeg'
    uri='data:'+mime+';base64,'+base64.b64encode(p.read_bytes()).decode('ascii')
    return f'<figure><img src="{uri}"><figcaption>{caption}</figcaption></figure>'

def bars(entries, maximum, suffix='%', cls='', ticks=None):
    out=f'<div class="bars {cls}">'
    for label, value, color in entries:
        out+=f'<div class="barrow"><div class="barlabel">{label}</div><div class="track"><div class="fill" style="width:{min(100,value/maximum*100):.5f}%;background:{color}"></div></div><div class="barvalue">{num(value)}{suffix}</div></div>'
    out+=f'<div class="scale">Trục tuyến tính: 0–{num(maximum,0)}{suffix}</div></div>'
    return out

def strict_rows(items, delay=False):
    rows=[]
    for name,m in items:
        assert abs(m['f1'] - 2*m['tp']/(2*m['tp']+m['fp']+m['fn'])) < 1e-10
        row=[esc(name),integer(m['tp']),integer(m['fp']),integer(m['fn']),pct(m['precision']),pct(m['recall']),'<b>'+pct(m['f1'])+'</b>',num(m['false_alerts_per_hour'])]
        if delay: row.append(num(m['mean_delay_seconds'],3))
        rows.append(row)
    return rows

STRICT=['Phương pháp','TP','FP','FN','P (%)','R (%)','F1 (%)','FP/giờ']
BLUE='#4b70a4';TEAL='#087f8c';AMBER='#ca8231';RED='#bd4e49';GRAY='#7b8796'

CSS='''
@page {size:1600px 900px;margin:0}
*{box-sizing:border-box}html,body{margin:0;padding:0;background:#e4e9ed;color:#172c40;font-family:"Segoe UI",Arial,sans-serif;-webkit-print-color-adjust:exact;print-color-adjust:exact}
.slide{width:1600px;height:900px;background:#f7f9fb;padding:42px 60px 26px;page-break-after:always;break-after:page;display:flex;flex-direction:column;overflow:hidden;position:relative}
.slide:last-child{page-break-after:auto;break-after:auto}.top{display:flex;justify-content:space-between;align-items:center;font-size:16px;letter-spacing:1.7px;font-weight:650;height:30px;flex-shrink:0;color:#5e7287}.brand:before{content:"";display:inline-block;width:11px;height:11px;margin-right:12px;background:#087f8c;border-radius:3px}.section{font-size:15px;color:#087f8c}
.heading{margin:19px 0 23px;flex-shrink:0}.heading h1{font-size:43px;line-height:1.15;letter-spacing:-1.1px;margin:0 0 10px;font-weight:700}.subtitle{font-size:21px;line-height:1.35;color:#627386;max-width:1450px}.body{flex:1;min-height:0;display:flex;flex-direction:column;gap:20px}.takeaway{background:#e7f0f2;border-left:5px solid #087f8c;padding:13px 19px;font-size:21px;line-height:1.4;margin-top:19px;flex-shrink:0}.footer{display:flex;justify-content:space-between;gap:20px;margin-top:16px;padding-top:10px;border-top:1px solid #d8e1e8;color:#6d7c8b;font-size:14px;line-height:1.3;flex-shrink:0}.footer .source{max-width:1320px}.page{white-space:nowrap}
.grid{display:grid;gap:22px;align-items:stretch;min-height:0}.c2{grid-template-columns:repeat(2,minmax(0,1fr))}.c3{grid-template-columns:repeat(3,minmax(0,1fr))}.c4{grid-template-columns:repeat(4,minmax(0,1fr))}.card{background:#fff;border:1px solid #dae3ea;border-radius:15px;padding:25px 28px;min-width:0}.card.teal{border-top:5px solid #087f8c}.card.blue{border-top:5px solid #4b70a4}.card.amber{border-top:5px solid #ca8231}.card.red{border-top:5px solid #bd4e49}.kicker{font-size:16px;letter-spacing:1.3px;font-weight:700;color:#087f8c;text-transform:uppercase;margin-bottom:12px}.card h3{font-size:28px;line-height:1.2;margin:0 0 16px;letter-spacing:-.3px}.card-body,p,li{font-size:23px;line-height:1.44}p{margin:0 0 14px}p:last-child{margin-bottom:0}ul{margin:0;padding-left:23px}li{padding-left:5px;margin:0 0 11px}li:last-child{margin-bottom:0}.muted{color:#637488}.small{font-size:19px;line-height:1.45}.small p,.small li{font-size:19px}.tiny{font-size:17px}.pill{display:inline-block;border-radius:20px;background:#e7eef6;color:#325881;font-size:16px;padding:5px 11px;font-weight:650}.warn{background:#f9ede3;color:#92591d}.bad{background:#f8e8e6;color:#993f3a}.metric{padding:24px 27px;border:1px solid #dae3ea;border-radius:15px;background:#fff}.big{font-size:64px;line-height:1.1;letter-spacing:-2px;font-weight:700;color:#087f8c;margin:12px 0 15px}.metric.amber .big{color:#b36e20}.metric.red .big{color:#b64c47}.metric p{font-size:21px;line-height:1.4}.lead{font-size:30px;line-height:1.35}.strong{font-weight:700}.formula{font-size:38px;font-weight:650;padding:23px 30px;background:#102b42;color:#fff;border-radius:12px;text-align:center}.label{font-size:18px;text-transform:uppercase;letter-spacing:1px;color:#657a8e;margin-bottom:10px}
table{border-collapse:separate;border-spacing:0;width:100%;font-size:21px;line-height:1.24;font-variant-numeric:tabular-nums;border:1px solid #dae3ea;border-radius:12px;overflow:hidden;background:#fff}th{background:#112e46;color:#fff;text-align:right;font-weight:600;font-size:18px;padding:13px 13px;white-space:nowrap}td{padding:12px 13px;text-align:right;border-bottom:1px solid #e5ebf0}tr:last-child td{border-bottom:0}th:first-child,td:first-child{text-align:left}tbody tr:nth-child(even){background:#edf3f6}td b{color:#076e7a}.compact{font-size:19px}.compact td{padding:10px 12px}.compact th{padding:11px 12px;font-size:17px}.sources{font-size:17px;table-layout:fixed}.sources td{padding:10px 12px;overflow-wrap:anywhere;vertical-align:top}.sources th{font-size:17px}.sources td:first-child{width:65px}.wrap{white-space:normal;overflow-wrap:anywhere}
.bars{display:flex;flex-direction:column;gap:17px;padding:12px 0}.barrow{display:grid;grid-template-columns:200px 1fr 113px;align-items:center;gap:16px;min-height:34px}.barlabel{font-size:20px}.track{height:24px;background:#e8eef3;border-radius:3px;position:relative}.fill{height:100%;border-radius:3px;min-width:1px}.barvalue{font-size:21px;text-align:right;font-weight:650;white-space:nowrap}.scale{font-size:16px;color:#728294;text-align:right;margin-top:2px}.chartcard{padding:23px 26px}.chartcard h3{font-size:25px;margin-bottom:16px}.chartcard .barrow{grid-template-columns:170px 1fr 100px;gap:10px}.chartcard .barlabel{font-size:19px}.chartcard .barvalue{font-size:20px}.stack{height:42px;display:flex;overflow:hidden;border-radius:5px;background:#e2e8ef}.stack span{display:flex;align-items:center;justify-content:center;font-size:20px;font-weight:600;color:white;min-width:1px}.stackrow{display:grid;grid-template-columns:190px 1fr;gap:20px;align-items:center;margin:17px 0}.legend{display:flex;gap:24px;font-size:18px}.dot{display:inline-block;width:12px;height:12px;border-radius:3px;margin-right:8px}.legend .dot{vertical-align:middle}.timeline{display:grid;grid-template-columns:repeat(5,1fr);gap:17px}.step{border-top:5px solid #4b70a4;padding:23px 20px;background:white;border-radius:9px}.step h3{font-size:26px;margin:10px 0 16px}.step p{font-size:20px}.step .num{font-size:17px;color:#6a7f94;font-weight:700}.flow{display:flex;align-items:center;gap:15px}.node{background:#fff;border:1px solid #cfdce6;padding:24px 20px;border-radius:13px;flex:1;min-width:0}.node h3{font-size:26px;margin:0 0 12px}.node p{font-size:20px;line-height:1.4}.node.dark{background:#102b42;color:#fff;border:0}.arrow{font-size:32px;color:#7c93a6}.tag{font-size:16px;font-weight:650;letter-spacing:1px;text-transform:uppercase;color:#087f8c;margin-bottom:12px}.splitflow{display:grid;grid-template-columns:1fr 1.6fr 1.2fr;gap:25px;align-items:stretch}.splitflow .node{display:flex;flex-direction:column;justify-content:center}.vertical{display:flex;flex-direction:column;gap:22px}.band{padding:21px 26px;border-radius:12px;background:#e7eef6;font-size:24px;line-height:1.4}.cover{background:#102b42;color:white}.cover .top{color:#9fb4c6}.cover .section{color:#6fced1}.cover .body{padding-top:42px}.cover-grid{display:grid;grid-template-columns:1.12fr 1fr;gap:42px;height:100%;align-items:center}.cover h1{font-size:64px;line-height:1.08;letter-spacing:-2px;margin:0 0 28px}.cover .accent{color:#73d0ce}.cover p{font-size:25px;line-height:1.45;color:#cadae6}.cover .footer{color:#9eb2c5;border-color:#345064}.cover-meta{font-size:18px;color:#a9becf;line-height:1.7;margin-top:28px}.cover figure{margin:0;background:#183a53;border:1px solid #3d5a70;border-radius:16px;overflow:hidden}.cover img{height:365px}.cover figcaption{color:#bbcfde;font-size:17px;padding:17px 21px}.eyebrow{font-size:18px;letter-spacing:3px;color:#7ac9ce;margin-bottom:24px}figure{margin:0;background:#fff;border-radius:13px;border:1px solid #dbe3eb;overflow:hidden;min-height:0}figure img{display:block;width:100%;height:300px;object-fit:contain;background:#132c3d}figcaption{font-size:17px;line-height:1.35;color:#687b8c;padding:15px 19px}.fillheight{height:100%}.fillheight img{height:calc(100% - 80px)}.spacer{height:7px}.mt{margin-top:16px}.nowrap{white-space:nowrap}.status{padding:21px 27px;border-radius:12px;background:#fff0e5;border:1px solid #ead0b6;color:#83531f;font-size:25px;line-height:1.4}
'''


def build(draft: Path):
    draft.mkdir(parents=True,exist_ok=True)
    data={k:json.loads((ROOT/v).read_text(encoding='utf-8')) for k,v in FILES.items() if v.endswith('.json')}
    old=data['S05']; hist=data['S06']; a=data['S12']; b=data['S13']; scope=data['S08']
    assert sha(ROOT/FILES['S05'])==hist['v033_original_reference']['sha256']
    assert sha(ROOT/FILES['S06'])=='bebe5a44c6d0ebd46e2d24da2c2d8912e6d070a240fe5df77569fcb0a1f3f7a3'
    pkey='Primary_F0_AND_B3_GRU_thr0.60';skey='Secondary_F3_OOF_T0_last_thr0.70'
    C='v033_cohort_c_strict';N='e4_new_test_full'
    oc=old['cohort_c_strict_combined_neg_76']
    slides=[]
    def slide(section,title,subtitle,body,takeaway,sources,cls=''):
        slides.append(dict(section=section,title=title,subtitle=subtitle,body=body,takeaway=takeaway,sources=sources,cls=cls))

    slide('BÁO CÁO NGHIÊN CỨU HỢP NHẤT','','',
      '<div class="cover-grid"><div><div class="eyebrow">ĐỒ ÁN CHUYÊN NGÀNH · UIT</div><h1>Phát hiện va chạm<br>từ CCTV<br><span class="accent">Từ E3 đến E4</span></h1><p>Phương pháp, dữ liệu, đánh giá sự kiện<br>và những giới hạn còn tồn tại.</p><div class="cover-meta">Hợp nhất báo cáo B0–E3 trước đây với E4a–E4d<br>và nghiên cứu tiếp nối đến v126 / v127.<br>Biên soạn: 13/12/2026 · Số đo mới nhất: 10/12/2026</div></div>'+image('accident_sample.png','Ảnh minh họa nguồn ACCIDENT từ bản báo cáo trước.<br>Không phải minh chứng rằng phương pháp mới phát hiện đúng.')+'</div>',
      '',['S01','S12','S13'],'cover')

    slide('TÓM TẮT','Tăng khả năng phát hiện, chưa kiểm soát được báo sai','Kết quả chính là Strict Event F1; không có một phần trăm chung thay cho hai cohort.',
      grid(metric('V126 · PRIMARY · NEW226',pct(a['cohorts'][N]['Primary']['f1'])+'%','147 TP / 154 FP / 70 FN.<br>Secondary: 50,80%.','teal'),metric('V126 · PRIMARY · COHORT C',pct(a['cohorts'][C]['Primary']['f1'])+'%','16 TP / 1.229 FP / 10 FN.<br>Secondary: 4,58%.','red'),metric('V127 · FUSION CUỐI',pct(b['cohorts'][N]['Primary']['f1'])+'%','Primary trên new226.<br>Cohort C: 1,17%.','amber'),columns=3)+grid(card('ĐÃ ĐO','Có tiến bộ trên new226','V126 cao hơn E3 chạy lại trên cùng tập; tác dụng tổng thể của pipeline được ghi nhận, chưa tách công từng yếu tố.'),card('CHƯA ĐẠT','Chưa có mô hình đạt mục tiêu chung','Không cấu hình Primary/Secondary nào vượt 50% Strict F1 ở cả Cohort C và new226.','red')),
      'Giữ cả thành công và thất bại: v127 là lượt Fusion cuối; v126 có điểm quan sát cao hơn nhưng không chọn ngược theo test.', ['S12','S13','S14'])

    slide('LỘ TRÌNH','Một mạch nghiên cứu, nhiều loại thí nghiệm','Mã vxxx định danh hồ sơ chạy; E3/E4 là giai đoạn hoặc thiết kế thí nghiệm.',
      '<div class="timeline">'+''.join(f'<div class="step"><div class="num">{n}</div><h3>{t}</h3><p>{x}</p></div>' for n,t,x in [('01','B0 → E3','Xây các baseline; học MLP/GRU; kiểm thứ tự thời gian và Fusion.'),('02','v033 / v036','Khóa 408 video; phân tích tổng quát hóa; kiểm parity B0/B1.'),('03','E4a → E4d','Mở dữ liệu, lọc candidate, sửa quyết định sự kiện; B0 hard-negative tách riêng.'),('04','Sau E4','Rà nhãn, nguồn và decoder; thử nhánh ngữ cảnh, biểu diễn không gian.'),('05','v126 / v127','Train T4 đã kiểm; sửa feature clock; chấm hai cohort và thử Fusion cuối.')])+'</div>'+grid(card('NGUYÊN TẮC','Giữ lịch sử bất biến','Không sửa cache/checkpoint/nhãn lịch sử để làm đẹp số. Replay khác runtime được ghi riêng.'),card('PHẠM VI BÁO CÁO','Không coi mọi vxxx là một ablation','Các lượt sau E4 đổi cả biểu diễn, supervision và pipeline; không quy toàn bộ chênh lệch cho một thao tác.')),
      'Báo cáo phân biệt: mốc phát triển → đối chứng khóa → nghiên cứu sau khi đã mở đối chứng.', ['S01','S06','S19'])

    slide('BÀI TOÁN','Cần phát hiện đúng sự kiện, không chỉ thấy xe gần nhau','Phạm vi: va chạm xe–xe từ camera CCTV cố định; suy luận nhân quả.',
      grid(card('ĐẦU VÀO','Video giám sát','Xe nhỏ, che khuất, ngã tư đông, ánh đèn và phối cảnh tạo tình huống khó. Bbox chồng nhau chưa chứng minh va chạm.'),card('ĐẦU RA','Cảnh báo có thời điểm','Cảnh báo trong cửa sổ impact → +0,50 giây; kèm bằng chứng để kiểm tra. Không đồng nhất detection với dự báo trước tai nạn.','teal'))+grid(card('RQ1 · CHẤT LƯỢNG','Thông tin thời gian có giúp giảm báo sai?','Cần xét false alarm cùng Recall trên cùng dữ liệu; giảm FP bằng cách bỏ sót nhiều hơn chưa đủ trả lời RQ1.'),card('RQ2 · CHI PHÍ','Mức cải thiện có đáng chi phí xử lý?','Đo FPS toàn pipeline, latency và VRAM. Benchmark E3 cũ không chứng minh tốc độ của nhánh E4 mới.')),
      'Mục tiêu thực nghiệm hiện hành: Strict F1 > 0,50 trên cả hai cohort với cùng cấu hình khóa từ validation.', ['S01','S20'])

    slide('DỮ LIỆU & NHÃN','Chọn theo loại nhãn thực sự có thể sử dụng','Số ảnh, số cửa sổ, số video và số camera là những đơn vị khác nhau.',
      table(['Nguồn','Vai trò đã dùng','Điều nhãn không tự chứng minh'],[
       ['ACCIDENT','Clip CCTV dương; mốc impact / vùng công khai','Không có nhãn cặp xe hoặc nhãn mọi frame cho mọi clip.'],
       ['TAD','Clip va chạm và clip tác giả gán normal','Normal cấp clip không biến toàn bộ nhãn dự án thành human gold.'],
       ['UA-DETRAC','Giao thông đông; âm khó; kiểm thị giác mẫu','Khác mã chuỗi không chứng minh khác camera/site.'],
       ['CADP 001407','Đối chiếu mapping / nhãn VATIC lịch sử','Một chuỗi không đủ đại diện tổng quát; FPS nguồn cần phân biệt.']])+grid(card('CHIA TẬP','Cách ly theo nguồn trước khi huấn luyện','Dùng source_group, alias nguồn và SHA; kiểm thêm camera và nguồn pretraining. Train dùng chung giữa phương pháp là hợp lệ.'),card('NHÃN YẾU','Verified không mặc nhiên là gold','Phân biệt nhãn tác giả, pseudo-label, review mẫu và điểm nền do trợ lý rà; giữ mức bằng chứng thực.','amber')),
      'Không tự gán mọi frame chưa có annotation là negative; không dùng test để chọn ngưỡng.', ['S01','S03','S06','S08'])

    slide('NỀN TẢNG TRƯỚC E3','B0/B1 tạo đối chứng ngoại hình; B2 tạo chuyển động','Giữ nội dung cốt lõi từ lần báo cáo trước, đúng phạm vi phép đo.',
      grid(card('B0 · ĐÁNH GIÁ ẢNH','YOLO vùng accident',table(['Run Kaggle','mAP50 %','mAP50–95 %'],[[r['run'],num(r['map50']),num(r['map50_95'])] for r in data['S02']['b0_kaggle_runs']],'compact')+'<p class="small mt">Cùng 307 ảnh validation; mAP ảnh không phải Strict F1 video.</p>'),card('B1 / B2','Lọc tín hiệu và tạo cặp xe',bullets(['B1: 31 đoạn ON thô → 11 với 3-of-5 / 13 với EMA trên 1.296 frame âm lịch sử.','B2: YOLO xe + ByteTrack → cặp phương tiện → khoảng cách, IoU, tiếp cận và luật chuyển động.','Số đoạn ON giảm là chẩn đoán flicker, chưa tự chứng minh giảm FP/giờ ở Recall tương đương.']))),
      'Giữ tách biệt metric ảnh, chẩn đoán tín hiệu và kết quả sự kiện cuối.', ['S01','S02'])

    slide('PHƯƠNG PHÁP E3','Hai nhánh trước Fusion, một evaluator chung','Nhánh accident và nhánh vehicle-motion có vai trò khác nhau.',
      '<div class="splitflow"><div class="node dark"><div class="tag">ĐẦU VÀO</div><h3>Video CCTV</h3><p>Chỉ frame hiện tại và quá khứ.</p></div><div class="vertical"><div class="node"><div class="tag">NGOẠI HÌNH</div><h3>B0 → B1</h3><p>Detector accident → EMA / k-of-N.</p></div><div class="node"><div class="tag">CHUYỂN ĐỘNG</div><h3>YOLO xe → ByteTrack → T0/B3</h3><p>Đặc trưng cặp xe → MLP / GRU nhân quả.</p></div></div><div class="vertical"><div class="node"><h3>Primary E3</h3><p>F0_AND: B1 ∧ B3-GRU, ngưỡng 0,60.</p></div><div class="node"><h3>Secondary E3</h3><p>F3 OOF Logistic với T0-last, ngưỡng 0,70.</p></div></div></div><div class="band">Cảnh báo → FSM / khử lặp → evaluator thời gian và video-level.</div>',
      'Cùng tên Primary/Secondary ở các lượt sau không có nghĩa giữ nguyên công thức Fusion E3.', ['S01','S04','S05'])

    slide('HỌC CHUỖI E3','T0 làm đối chứng, B3 kiểm vai trò thứ tự thời gian','E3: 461 train / 135 validation windows; không đọc các số này như số video.',
      grid(card('KIẾN TRÚC','Cửa sổ cặp xe',table(['Mô hình','Đầu vào lịch sử'],[['T0-last','Vector 21 chiều tại bước cuối'],['T0-agg','67 chiều thống kê cửa sổ'],['B3-GRU','8 × 21 theo thứ tự'],['B3-TimeAware','16 × 14; có thời gian thực']],'compact')+'<p class="small mt">E0 → E3: tổng cửa sổ 414 → 596. Nhãn near-miss mining vẫn là nhãn yếu.</p>'),card('ABLATION · 3 SEED','PR-AUC validation (%)',bars([('GRU đúng thứ tự',78.27,TEAL),('GRU xáo trộn',74.23,GRAY),('TimeAware đúng',76.73,BLUE),('TimeAware xáo',69.26,GRAY)],100)+'<p class="small">Mức giảm trung bình: 4,04 và 7,47 điểm phần trăm; không suy thành cải thiện trên camera mới.</p>','chartcard')),
      'Ablation ủng hộ vai trò thông tin thời gian trên validation này; chưa giải quyết tổng quát hóa.', ['S02','S03'])

    slide('KẾT QUẢ E3 · DEVELOPMENT','Fusion có ích trên tập hiệu chuẩn đã sử dụng','75 video development: 56 dương và 19 âm; không phải kết quả test mới.',
      grid(metric('PRIMARY E3 · F0_AND','43,59%','Strict F1<br>17 TP / 5 FP / 39 FN'),metric('SECONDARY E3 · F3 OOF','42,11%','Strict F1<br>16 TP / 4 FP / 40 FN'),columns=2)+table(['Cấu hình','Precision %','Recall %','Nhận xét'],[['Primary','77,27','30,36','Precision cao nhưng bỏ sót 39/56 sự kiện.'],['Secondary','80,00','28,57','Điểm chọn trên development; cần kiểm ngoài tập.']])+ '<p class="small muted">Hiệu chỉnh ngưỡng và dedup có thể cùng làm giảm FP và TP; không lấy điểm development làm bằng chứng tổng quát.</p>',
      'Kết quả development là lý do mở kiểm chứng E3 trên bộ 408 video, không phải kết luận đã thành công.', ['S01','S04'])

    slide('GIAO THỨC','Strict Event F1 khác F1 của cả video','Giữ [t_impact, t_impact + 0,50s], toàn thời lượng âm và các cảnh báo lặp.',
      '<div class="flow"><div class="node"><h3>Trước impact</h3><p>Không tính TP. Ngoài vùng nhãn: unknown hoặc preexisting theo policy.</p></div><div class="arrow">→</div><div class="node dark"><h3>Impact → +0,50s</h3><p>Cảnh báo khớp đầu: TP.<br>Lặp trong cửa sổ: bị tính FP.</p></div><div class="arrow">→</div><div class="node"><h3>Sau cửa sổ</h3><p>Không tính TP. Vùng chưa có nhãn đầy đủ vẫn có thể là unknown.</p></div></div>'+grid(card('STRICT EVENT','Định vị đúng thời điểm','F1 = 2TP / (2TP + FP + FN). FP/giờ chỉ dùng cảnh báo sai trên tổng thời lượng video âm.'),card('VIDEO-LEVEL','Có cảnh báo đâu đó trong clip','Mỗi clip tối đa một TP/FP video; không đòi cảnh báo nằm trong cửa sổ va chạm. Chỉ là chỉ tiêu phụ.')),
      'Đính chính bản slide trước: không tự tính mọi cảnh báo ngoài cửa sổ trên clip dương thành FP.', ['S18','S05','S12'])

    e3names=[('T0-last','E3_T0_last'),('T0-agg','E3_T0_agg'),('B3-GRU','E3_B3_GRU'),('B3-TimeAware','E3_B3_TimeAware'),('Primary F0',pkey),('Secondary F3',skey)]
    slide('KẾT QUẢ E3 · V033 GỐC','Cohort C cho thấy vấn đề báo sai rất lớn','Cùng 102 video strict: 26 sự kiện dương / 76 video âm. Các tỷ lệ P/R/F1 dưới đây là %. ',
      table(STRICT,strict_rows([(n,oc[k]) for n,k in e3names]),'compact')+grid(metric('PRIMARY E3 · COHORT C',pct(oc[pkey]['f1'])+'%','4 TP, nhưng 800 FP.','red'),metric('SECONDARY E3 · COHORT C',pct(oc[skey]['f1'])+'%','3 TP, nhưng 385 FP.','red')),
      'V033 là mốc E3 gốc. B0/B1 có lỗi cap được kiểm riêng ở phụ lục, không trộn vào bảng này.', ['S05'])

    slide('TỪ E3 SANG E4','Điểm validation tốt chưa đi theo sang cohort khác','Giữ các số lịch sử; cập nhật giới hạn nguồn và camera theo audit sau đó.',
      grid(card('PRIMARY E3','Strict F1 qua các tập',bars([('Dev · 75 video',43.59,TEAL),('Cohort B · 344',9.03,BLUE),('Cohort C · 102',100*oc[pkey]['f1'],RED)],50),'chartcard'),card('ĐÍNH CHÍNH BẢN TRƯỚC','Ba giới hạn cần nói rõ',bullets(['Cohort C là bộ đối chứng lịch sử; hiện đã mở nhiều lần, không còn là test mới nguyên vẹn.','Audit sau đó phát hiện exposure theo nguồn/camera ở một số pipeline cũ; không khẳng định “0% camera overlap” tuyệt đối.','Cohort B/C là các tập con khác nhau trong 408 video; không cộng các kích thước cohort thành tổng độc lập.']),'amber')),
      'E4 được mở để kiểm dữ liệu và cơ chế quyết định; không chỉ tăng độ phức tạp mô hình.', ['S01','S05','S06','S14'])

    slide('THIẾT KẾ E4','Tách từng yếu tố trước khi kết hợp','T0-last / T0-agg / B3-GRU / B3-TimeAware giữ họ kiến trúc trong E4 ban đầu.',
      table(['Thành phần','Thay đổi được kiểm','Đối chứng cần giữ'],[['E4a','Mở dữ liệu train/validation','Recipe và kiến trúc E3; control sửa nguồn riêng.'],['E4b','Lọc candidate: persistence / gần nhau / tiếp cận','Đánh giá với E4a trước temporal scoring.'],['E4c','Sửa quyết định sự kiện: xác nhận / khử lặp','Chọn trên validation; kiểm riêng với E4a.'],['E4d','E4a + E4b + E4c','Không quy riêng toàn bộ lợi ích cho một yếu tố.'],['B0 hard-negative','Retrain accident detector với âm khó','Nhánh riêng; matched control; không sửa B0 cũ.']])+ '<div class="band">Điều kiện vận hành mới: mọi train, decode, trích đặc trưng và inference nặng chỉ trên Kaggle miễn phí.</div>',
      'Những run local đã hoàn tất trước chỉ dẫn mới vẫn được ghi đúng là LOCAL, không đổi nhãn thành Kaggle.', ['S06','S19','S20'])

    slide('E4 · GOVERNANCE','Sàng lọc 8 chuỗi UA-DETRAC, rồi loại khỏi development','Kiểm thị giác thực tế không đồng nghĩa đã chứng minh độc lập camera.',
      grid(metric('SÀNG LỌC MẪU','1.024','Frame mẫu từ 8 chuỗi; 0 va chạm / hậu va chạm quan sát trong mẫu.'),metric('UA TRAIN / VALIDATION','0','Audit camera không chứng nhận được development độc lập; giữ loại khỏi train/val.','amber'),metric('UA NEW226','2','MVI_39371 và MVI_40701.<br>6 chuỗi mới còn lại không dùng development.', 'teal'),columns=3)+grid(card('BẢO TOÀN','32 chuỗi v009 giữ loại trừ','Không đổi nhãn hoặc đưa camera đối chứng trở lại train để cải thiện điểm.'),card('GIỚI HẠN','Không chứng nhận mọi frame','Mẫu có thể bỏ lỡ va chạm bị che khuất; hai mã chuỗi mới không tự là hai site camera mới.','amber')),
      'Kết luận đúng: không thấy va chạm trong mẫu đã rà; không gọi đây là chứng nhận toàn chuỗi hoặc toàn bộ camera.', ['S17','S08','S06'])

    slide('E4 · QUY MÔ BAN ĐẦU','Phân biệt kế hoạch, manifest video và release cửa sổ','Không gộp số liệu của E4 ban đầu với release scene-level ở các lượt sau.',
      grid(card('E4 BAN ĐẦU · MANIFEST VIDEO','731 train / 139 validation',table(['Vai trò','ACCIDENT','TAD','CADP'],[['Train','720','10','1'],['Validation','129','10','0']],'compact')+'<p class="small mt">Đây là manifest đã kiểm của v053, không phải số train 726 của nhánh mới.</p>'),card('RELEASE TEMPORAL E4','1.452 cửa sổ',table(['Vai trò','Windows','Source groups'],[['Train','1.184','398'],['Validation','268','87']],'compact')+'<p class="small mt">556 video có record; 264 cửa sổ dương / 1.188 âm. Nhiều provenance còn yếu.</p>'))+ '<div class="band"><b>Đối chứng new226:</b> 217 ACCIDENT dương + 7 TAD normal + 2 UA-DETRAC. Giữ cùng phạm vi cho các bảng Final chính.</div>',
      'Số nhóm nguồn khai báo không phải số camera vật lý đã được xác minh độc lập.', ['S06'])

    factor=[('E3 replay','E3'),('E3 sửa nguồn (control)','E3_repaired_control'),('E4a · mở dữ liệu','E4a'),('E4b · candidate','E4b'),('E4c · decision','E4c'),('E4d · kết hợp','E4d')]
    for cohort,label,comment in [(C,'Cohort C','E4b/d giảm FP so E4a; chỉ 3/26 TP. E4c không đổi số đếm tại cấu hình đã khóa.'),(N,'new226','E4a–d chưa vượt E3 replay trên new226. Tăng dữ liệu đơn thuần chưa tạo cải thiện rõ.')]:
        slide('E4a–E4d · KẾT QUẢ',f'Các yếu tố E4 ban đầu trên {label}','Bảng Primary cố định ở v053; E3 replay được giữ riêng với bản v033 gốc.',
          table(STRICT,strict_rows([(n,hist['tables'][cohort][k]) for n,k in factor]),'compact')+grid(card('QUAN SÁT','Hiệu quả giới hạn',comment),card('PHÉP SO SÁNH','Không bỏ qua control','E3 sửa nguồn khác E3 frozen; xem E4a so control để hạn chế gán công sai cho mở dữ liệu.','amber')),
          'Đây là kết quả E4 ban đầu; các lượt scene-level v126/v127 sau đó là pipeline khác, không gọi là ablation một biến.', ['S06'])

    slide('B0 RETRAIN · FACTOR RIÊNG','Thêm hard negatives chưa cải thiện B0 ở phép đo sự kiện','Matched control và hard-negative được báo riêng; không thay thế B0 frozen.',
      table(['Tập / nhánh','TP','FP','FN','P %','R %','F1 %','FP/giờ'],strict_rows([(c+' · '+n,hist['tables'][cohort][k]) for cohort,c in [(C,'C'),(N,'new226')] for n,k in [('Control','B0_control'),('Hard-negative','B0_hardneg')]]))+grid(card('PROVENANCE','Run lịch sử đã train LOCAL','Control / hard-negative là kết quả đã hoàn tất; không trình bày thành train T4. Không mở lại run chỉ để đổi nền tảng.'),card('GIỚI HẠN AUDIT','Có vấn đề exposure cần công bố','Bg41/Cbg1 tạo caveat camera ở B0 và pipeline phụ thuộc B0. Nhánh mới đã loại bg41 và không dùng đầu vào B0.','amber')),
      'B0 hard-negative không làm giảm FN 210/217 trên new226; không gọi retrain này là giải pháp thành công.', ['S06','S14'])

    slide('SAU E4 · CHẨN ĐOÁN','Nút thắt xuất hiện trước cả bộ phân loại temporal','Evidence lỗi v053 cho thấy thiếu candidate, thiếu track và tương tác với quyết định sự kiện.',
      grid(card('COVERAGE','Không có đầu vào thì GRU không cứu được',bullets(['50 ca phân tích không có B2 candidate trong cửa sổ strict.','59 ca có ít hơn hai track trong cửa sổ.','Các số là nhóm chẩn đoán; không tự cộng thành một phân hoạch FN.'])),card('QUYẾT ĐỊNH','Cảnh báo trước impact có thể khóa mất TP',bullets(['60 ca được gắn proxy xác nhận / dedup / cooldown / episode trước impact.','Trong 60 ca đó, 51 có cảnh báo trước impact.','22 ca dưới ngưỡng; cũng cần xét ánh sáng, vật thể nhỏ và che khuất.']),'amber'))+ '<div class="status">Hướng nghiên cứu tiếp: tín hiệu scene-level nhân quả để giảm phụ thuộc vào việc đã có đủ hai track.</div>',
      'Các đếm lỗi và quan sát là bằng chứng định hướng; chưa phải chứng minh nhân quả đầy đủ cho mọi FN.', ['S06','S16'])

    slide('NGHIÊN CỨU TIẾP NỐI','Thử ngữ cảnh và biểu diễn không gian, không chạy theo vxxx','Các nhánh đã hoàn tất được so trên cùng hai cohort; mỗi lượt dùng lựa chọn validation của chính nó.',
      table(['Mốc','Hướng thử','C Primary F1 %','new226 Primary F1 %'],[
       ['v096','Generic encoder; sửa nguồn camera', '0,81','48,19'],
       ['v101','Motion/background calibration','1,52','48,38'],
       ['v104','Regularized scene linear probe','0,68','45,40'],
       ['v115','Fusion search; validation chọn context-only','1,21','48,92'],
       ['v126','Spatial linear + causal contrast','2,52','56,76'],
       ['v127','Kết hợp spatial và context','1,17','53,47']])+ '<p class="small muted">Bảng mô tả tiến trình toàn pipeline, không phải learning curve hay thí nghiệm chỉ đổi một biến. Các cohort đã được mở làm đối chứng.</p>',
      'V110 không có Final hoàn chỉnh nên không được điền một điểm Final giả vào bảng nghiên cứu.', ['S14','S15'])

    slide('NHÁNH MỚI · PHƯƠNG PHÁP','Đọc biểu diễn không gian hiện tại và quá khứ','V126 dùng đúng ba linear head đã train ở v122; không retrain trong bước đánh giá.',
      '<div class="flow"><div class="node dark"><h3>Frame tại t</h3><p>Không dùng GT crop khi triển khai.<br>Chỉ hiện tại / quá khứ.</p></div><div class="arrow">→</div><div class="node"><h3>Encoder COCO frozen</h3><p>Đặc trưng P3 tại 960.<br>Không dùng project B0.</p></div><div class="arrow">→</div><div class="node"><h3>A + D</h3><p>Ngoại hình hiện tại và biến đổi so với quá khứ thực.</p></div><div class="arrow">→</div><div class="node"><h3>Linear head</h3><p>129 tham số / seed.<br>Supervision vùng / điểm.</p></div></div>'+grid(card('SUY LUẬN','Không bắt buộc có hai track','Tín hiệu scene-level có thể phát hiện khi candidate/tracker cũ thiếu đầu vào; vẫn cần đo báo sai trên normal.'),card('THỜI GIAN','Contrast EMA nhân quả','Raw và các contrast EMA được so trên validation. Cấu hình v126 chọn contrast 4s + causal peak.')),
      'Số tham số head nhỏ không có nghĩa toàn pipeline rẻ: vẫn phải tính encoder, decode và xử lý thời gian.', ['S12','S09'])

    slide('NHÁNH MỚI · DỮ LIỆU & TRAIN','726 train / 134 validation; 3 seed trên Kaggle T4','Release v010 spatial scene; khác release cửa sổ của E4 ban đầu.',
      grid(card('QUY MÔ VIDEO','Train / validation',table(['Vai trò','ACC dương','TAD normal','Nhóm nguồn'],[['Train','709','17','587'],['Validation','124','10','118']],'compact')+'<p class="small mt">0 UA development. Điểm BG nằm trong video đã có, không cộng thành clip độc lập mới.</p>'),card('TRAIN ĐÃ CHẠY','88 epoch thực',table(['Seed','Epoch thực','Best epoch'],[[str(r['seed']),str(r['epochs']),str(r['best_epoch'])] for r in sorted(data['S09']['runs'],key=lambda r:r['seed'])],'compact')+'<p class="small mt">Delayed early stopping bắt đầu epoch 21. Lưu riêng checkpoint và hash từng seed.</p>'))+ '<div class="band">Supervised observations: train 709 dương + 136 normal + 48 BG; validation 124 dương + 80 normal + 30 BG. Đây không phải nhãn dense cho mọi frame.</div>',
      'Toàn bộ train mới ở Kaggle; author/assistant labels không được nâng thành human gold chỉ bằng tên trạng thái verified.', ['S08','S09','S12'])

    slide('KIỂM CHỨNG RUNTIME','Sửa feature clock sau khi cô lập pixel → tensor → score','V125 dừng trước Final khi guard không đạt; v126 sửa pipeline mới, không sửa cache lịch sử.',
      grid(card('NGUYÊN NHÂN','Clock feature khác clock native','Cache train dùng round(PTS, 6), còn stream dùng PTS chính xác. Chênh dt nhỏ có thể đổi bin F16 của đặc trưng đạo hàm.'),card('ĐỐI CHỨNG THỰC','4 video validation',bullets(['Pixel MP4/PNG lossless trùng trong 4 ca kiểm.','Tensor RGB cố định và F16 sau sửa trùng; sai khác prefix-mode bằng 0.','Native GT và timestamp sự kiện không đổi.']),'teal'))+grid(metric('GUARD ĐẦY ĐỦ · 3 SEED','702','So sánh score = 234 điểm validation × 3 seed.<br>Tolerance giữ 10⁻⁵.'),metric('MAX PROBABILITY DELTA','2,98 × 10⁻⁷','Sau sửa trên 702 so sánh; không nới tolerance để vượt kiểm.')),
      'Đạt parity ở các phép kiểm đã thực hiện; không quy mức tăng F1 của cả pipeline cho riêng sửa clock.', ['S10','S11','S12'])

    slide('KHÓA VALIDATION','Primary / Secondary được chọn trước khi chấm cohort','Cùng cấu hình toàn cục áp dụng cho C và new226; không dùng hai ngưỡng riêng theo tập.',
      table(['Lượt / profile','Tín hiệu đã chọn','Ngưỡng','VAL TP/FP/FN','VAL F1 %'],[
       ['v126 Primary','Spatial contrast 4s; causal peak','0,20','83 / 81 / 41','57,64'],
       ['v126 Secondary','Spatial contrast 4s; causal peak','0,30','53 / 41 / 71','48,62'],
       ['v127 Primary','0,75 spatial + 0,25 context','0,25','91 / 52 / 33','68,16'],
       ['v127 Secondary','0,50 spatial + 0,50 context','0,45','52 / 9 / 72','56,22']])+grid(card('V127 · 11 PHƯƠNG ÁN','Fusion tốt hơn trên validation','Nhưng validation có 10 TAD normal, không có UA development được chứng nhận. Không mặc định điểm tốt hơn sẽ chuyển sang UA.'),card('KHÓA MÔ HÌNH','Không chọn test-best','Giữ các operator, threshold và checkpoint theo lock. Không ghép Secondary ở C với Primary ở new226 để tạo kết quả chung.','amber')),
      'V127 không có fit mới: dùng 3 model v122/T4 và 6 model context v101/Kaggle CPU; metadata cũ được đính chính riêng.', ['S12','S13','S15'])

    for cohort,label,oldp,olds in [(N,'new226',hist['tables'][N]['E3'],hist['tables'][N]['E3_Secondary_F3']),(C,'Cohort C',oc[pkey],oc[skey])]:
        enp=[('E3 '+('replay' if cohort==N else 'gốc'),100*oldp['f1'],BLUE),('E4d ban đầu',100*hist['tables'][cohort]['E4d']['f1'],GRAY),('v126',100*a['cohorts'][cohort]['Primary']['f1'],TEAL),('v127 Fusion',100*b['cohorts'][cohort]['Primary']['f1'],AMBER)]
        ens=[('E3 '+('replay' if cohort==N else 'gốc'),100*olds['f1'],BLUE),('v126',100*a['cohorts'][cohort]['Secondary']['f1'],TEAL),('v127 Fusion',100*b['cohorts'][cohort]['Secondary']['f1'],AMBER)]
        subtitle='217 dương / 9 âm. E3 trên tập mới là replay checkpoint đóng băng.' if cohort==N else '26 dương / 76 âm. Cùng thang 0–100% với trang new226 để không che giấu mức điểm thấp.'
        note='V126 vượt 50% ở cả hai profile trên new226; Fusion v127 không giữ được mức cải thiện này.' if cohort==N else 'Không phương pháp nào gần 50% trên Cohort C; các giá trị 1–5% là F1 thấp thực, không phải định dạng sai.'
        slide('FINAL · ĐỐI CHIẾU',f'Strict Event F1 trên {label}',subtitle,
          grid(card('PROFILE CHÍNH','Primary',bars(enp,100),'chartcard'),card('PROFILE PHỤ','Secondary',bars(ens,100),'chartcard'))+ '<div class="status">'+note+'</div>',
          'Ngưỡng 50% phải đạt riêng trên cả hai cohort; không lấy trung bình và không đổi thang để gọi đã đạt.', ['S05','S06','S12','S13'])

    nr=[('E3 Primary replay',hist['tables'][N]['E3']),('E3 Secondary replay',hist['tables'][N]['E3_Secondary_F3'])]
    cr=[('E3 Primary gốc',oc[pkey]),('E3 Secondary gốc',oc[skey]),('E3 Primary replay',hist['tables'][C]['E3']),('E3 Secondary replay',hist['tables'][C]['E3_Secondary_F3'])]
    for v,d in [('v126',a),('v127',b)]:
        for profile in ['Primary','Secondary']:
            nr.append((v+' '+profile,d['cohorts'][N][profile]));cr.append((v+' '+profile,d['cohorts'][C][profile]))
    for title,rows,sub,foot in [('new226',nr,'E3 replay và các pipeline mới, cùng 217 sự kiện / 9 video âm.','V126 Primary: TP 37 → 147 so E3 replay, nhưng FP 64 → 154. Secondary: TP 47 → 95 với tổng FP giữ 62.'),('Cohort C',cr,'Giữ riêng bản E3 gốc v033 và replay: cùng GT, còn khác runtime/cache.','V126 bắt thêm sự kiện nhưng FP vẫn cao hơn E3 gốc; v127 tăng báo sai mạnh hơn nữa.')]:
        slide('FINAL · BẢNG ĐẦY ĐỦ',f'Tất cả chỉ số sự kiện trên {title}',sub,
          table(STRICT+['Trễ TB (s)'],strict_rows(rows,True),'compact')+'<p class="small muted">P/R/F1 tính theo %. Trễ TB chỉ trên TP; không phải tốc độ xử lý. FP/giờ dùng thời lượng âm, không dùng tổng thời lượng mọi video.</p>',
          foot,['S05','S06','S12','S13'])

    def stackrow(label,ua,tad):
        total=ua+tad
        return f'<div class="stackrow"><div>{label}<br><span class="small muted">{integer(total)} FA âm</span></div><div class="stack"><span style="width:{100*ua/total}%;background:{BLUE}">{integer(ua)}</span><span style="width:{100*tad/total}%;background:{AMBER}">{integer(tad)}</span></div></div>'
    slide('PHÂN TÍCH LỖI','UA-DETRAC vẫn chi phối báo sai trên Cohort C','Đếm dưới đây là false alerts trên video âm; chưa gồm duplicate trong cửa sổ dương.',
      grid(card('PRIMARY · PHÂN RÃ NGUỒN','Cảnh đông vẫn là nút thắt',stackrow('E3 gốc',765,35)+stackrow('v126',1044,180)+stackrow('v127',2972,67)+'<div class="legend"><span><i class="dot" style="background:'+BLUE+'"></i>UA-DETRAC</span><span><i class="dot" style="background:'+AMBER+'"></i>TAD normal</span></div><p class="small mt">Thanh biểu diễn tỷ trọng trong từng lượt, không biểu diễn độ dài tương ứng tổng FA.</p>'),card('GIẢ THUYẾT CẦN KIỂM','Fusion có thể đi theo tín hiệu context',bullets(['V127 giảm FA TAD Primary 180 → 67, nhưng tăng FA UA 1.044 → 2.972 so v126.','Weighted mean không bắt buộc hai nhánh cùng xác nhận: context đủ lớn có thể tự đẩy score qua ngưỡng.','Đây là tính chất công thức và quan sát kết quả; chưa chứng minh mọi FP đều có cùng nguyên nhân.']),'amber')),
      'Validation thiếu UA độc lập là giới hạn bao phủ; không giải quyết bằng đưa protected/test UA vào train.', ['S01','S12','S13','S16'])

    video_rows=[]
    for v,vd in [('E3',{'Primary':old['cohort_c_video_level_combined_neg_76'][pkey],'Secondary':old['cohort_c_video_level_combined_neg_76'][skey]}),('v126',a['cohort_c_video_level']),('v127',b['cohort_c_video_level'])]:
        for profile,m in vd.items():
            tp,fp,fn,tn=[m[k] for k in ['tp','fp','fn','tn']]
            video_rows.append([v+' '+profile,f'{tp}/{fp}/{fn}/{tn}',num(100*tp/(tp+fp)),num(100*tp/(tp+fn)),num(100*2*tp/(2*tp+fp+fn)),num(100*(tp+tn)/107),num(100*fp/76)])
    slide('CHỈ TIÊU PHỤ','F1 video cao hơn không thay được F1 sự kiện','107 video C: 31 dương / 76 âm; chỉ cần có một cảnh báo bất kỳ trong clip.',
      table(['Profile','TP/FP/FN/TN','P %','R %','F1 video %','Accuracy %','Video âm FA %'],video_rows,'compact')+grid(card('VÍ DỤ · V126 PRIMARY','Recall video 100%','31/31 video dương có cảnh báo, nhưng 74/76 video âm cũng bị cảnh báo sai. Không thể gọi đây là hệ thống tốt.'),card('ĐỌC ĐÚNG PHẦN TRĂM','F1 45,59% và F1 2,52% cùng tồn tại','45,59% là F1 video; 2,52% là Strict Event F1 trên tập strict102 của cùng profile.','amber')),
      'Accuracy, Recall, mAP và confidence không được thay cột Strict Event F1 để tuyên bố đạt mục tiêu.', ['S05','S12','S13'])

    slide('KẾT LUẬN NGHIÊN CỨU','Có tiến bộ đo được, chưa giải quyết triệt để bài toán','Các câu trả lời phải phù hợp phạm vi dữ liệu, nhãn và phép đo đã có.',
      grid(card('RQ1 · HIỆU QUẢ','Tín hiệu thời gian hữu ích nhưng chưa đủ',bullets(['E3 ablation: xáo thứ tự làm giảm PR-AUC validation.','Nhánh mới tăng Strict F1 trên new226; chưa kiểm soát FA trên Cohort C.','Chưa chứng minh giảm báo sai ở Recall tương đương và tổng quát qua camera.']),'teal'),card('RQ2 · CHI PHÍ','Chưa có benchmark tương đương cho nhánh mới',bullets(['E3 có benchmark RTX 3050 Ti lịch sử; không chạy lại laptop trong lượt này.','Ba head 129 tham số không đại diện chi phí encoder và decode.','Không dùng thời gian batch Kaggle để gọi FPS streaming thực tế.']),'amber'))+ '<div class="status"><b>Trạng thái mục tiêu:</b> chưa đạt Strict F1 > 50% trên cả C và new226 với cùng profile khóa từ validation.</div>',
      'Đóng góp thực nghiệm: bộ đối chứng, tách yếu tố, audit nguồn/runtime và lưu đầy đủ kết quả thành công lẫn thất bại.', ['S03','S07','S12','S13','S14'])

    slide('HƯỚNG TIẾP THEO','Ưu tiên âm khó độc lập và kiểm định tín hiệu sự kiện','Đây là kế hoạch nghiên cứu, chưa phải thí nghiệm đã chạy hoặc cam kết điểm số.',
      '<div class="timeline">'+''.join(f'<div class="step"><div class="num">{n}</div><h3>{t}</h3><p>{x}</p></div>' for n,t,x in [('01','Nhãn & camera','Tạo normal development độc lập có camera/site rõ; không tái sử dụng protected C/new.'),('02','Tín hiệu lỗi','Rà FP/score/persistence theo frame trên development; tách chuyển động thường và va chạm.'),('03','Khóa protocol','Preregister chọn cấu hình, mức Recall và false-alarm target trên validation.'),('04','Kaggle free','Smoke test thực, train và inference trên cloud; giữ checkpoint và dữ liệu có hash.'),('05','Đánh giá mới','Dùng cohort mới chưa mở nếu muốn kết luận độc lập; báo đủ F1/FA/latency.')])+'</div><div class="band">Giữ Cohort C và new226 làm đối chứng đã sử dụng; không gọi lại là test pristine sau nhiều vòng nghiên cứu.</div>',
      'Cải thiện được xác nhận bằng phép đo mới và giới hạn rõ, không bằng tăng số phiên bản hoặc hứa vượt một phần trăm.', ['S16','S19','S20'])

    slide('PHỤ LỤC A · PARITY','B0/B1: bỏ cap một sự kiện thay đổi kết quả ra sao?','Lỗi cap inc_cnt == 0 của worker v033 chỉ áp lên emissions B0/B1; không tự làm mất hiệu lực Fusion E3.',
      table(['Baseline / policy','TP','FP','FN','Strict F1 %','Ghi chú'],[
       ['B0 v033 · cap 1','1','72','25','2,02','Số lịch sử; giữ nguyên.'],
       ['B0 v036 · uncapped','1','552','25','0,35','Cùng strict102; quiet=30.'],
       ['B1 v033 · cap 1','1','68','25','2,11','Số lịch sử; giữ nguyên.'],
       ['B1 v036 · uncapped','1','523','25','0,36','Không áp cap cho đối chứng mới.']])+grid(card('HIỂU ĐÚNG','Bỏ cap không tự tăng TP','Giả thuyết “trước impact đã báo nên cap làm mất TP” cần kiểm; thực tế bỏ cap vẫn chỉ TP=1/26.'),card('GIỮ CÔNG BẰNG','Không cap các phương pháp khác để hạ FP','Báo bảng parity riêng và dùng cùng giao thức không cap trong các phép so mới.')),
      'Không so B0 cap với phương pháp uncapped rồi gán toàn bộ chênh lệch FP cho chất lượng mô hình.', ['S01','S06'])

    # Preserve final-calibration rows from the first E4 report as a separate stage.
    slide('PHỤ LỤC B · E4 FINAL BAN ĐẦU','Fusion đã hiệu chuẩn ở v053 cũng được giữ trong báo cáo','Các dòng này khác E4d cố định và khác scene-level v126/v127.',
      table(STRICT,strict_rows([(label+' '+p,hist['tables'][c][k]) for c,label in [(C,'C'),(N,'new226')] for p,k in [('Primary','Final_Primary'),('Secondary','Final_Secondary')]]))+grid(card('KHÔNG BỎ MỐC','Lịch sử E4 có nhiều lớp kết quả','E4a/b/c/d phục vụ phân tích từng yếu tố. Final Primary/Secondary có thêm bước hiệu chuẩn Fusion riêng.'),card('KHÔNG GỘP CÔNG','Tách thay đổi threshold khỏi mô hình','Nếu tốt hơn nhờ hiệu chuẩn hoặc luật quyết định, phải ghi đúng đóng góp đó, không gọi riêng train cải thiện.')),
      'E4 Final ban đầu vẫn thấp trên cả hai cohort; đó là căn cứ mở nghiên cứu tiếp nối.', ['S06'])

    bench=data['S07']['single_stream_configs']
    slide('PHỤ LỤC C · BENCHMARK LỊCH SỬ','Chi phí E3 trên RTX 3050 Ti, không phải số của E4 mới','755 frame / 5 video trong benchmark đã lưu; không chạy model hay decode trên laptop ở lượt làm báo cáo.',
      table(['Cấu hình','FPS E2E','Latency p50 ms','Latency p95 ms','VRAM process MB'],[[esc(r['config']),num(r['mean_e2e_fps']),num(r['latency_e2e_ms']['p50']),num(r['latency_e2e_ms']['p95']),num(r['gpu_memory']['cuda_process_used_mb'],1)] for r in bench],'compact')+'<p class="small muted">Đây là phạm vi benchmark cũ, không chứng nhận online/video dài ổn định. Trễ xử lý frame khác event delay. T4 train không được so trực tiếp với throughput laptop.</p>',
      'Nhánh scene-level và Fusion mới chưa có benchmark E2E tương đương; các ô thiếu bằng chứng được để NA, không suy từ head size.', ['S07'])

    slide('PHỤ LỤC D · GIỚI HẠN','Những điều chưa được bằng chứng hiện tại bảo đảm','Các điều chỉnh này cập nhật cách diễn giải, không sửa artifact lịch sử.',
      table(['Vấn đề','Đã có bằng chứng gì?','Giới hạn cần công bố'],[
       ['Leakage khai báo','Release mới có 0 trùng video/source_group/SHA khai báo.','Không tự là chứng nhận toàn bộ physical camera/pretraining.'],
       ['B0 exposure','Bg41/Cbg1 được nhận diện; nhánh mới loại bg41, không dùng B0.','Caveat cho pipeline B0 cũ; không blanket mọi standalone E3 head.'],
       ['Nhãn thời gian','Giữ impact gốc và cửa sổ +0,50s.','Author keyframe/điểm không đồng nhất human first-contact gold.'],
       ['Normal exposure','C: 3.662,05s; new226: 237,24s.','FP/giờ là chuẩn hóa mẫu ngắn, không là tần suất đường thật.'],
       ['Cohort đã mở','C/new được dùng để đối chiếu nghiên cứu.','Không coi là ước lượng test mới không thiên lệch.'],
       ['Metric còn thiếu','Có strict/video metrics và benchmark E3.','Chưa có pair PR-AUC/correct-pair recall/E2E chung cho nhánh mới.']],'compact'),
      'Không dùng clean220, video accuracy hay một diagnostic test-best để thay mục tiêu trên đủ hai cohort.', ['S06','S08','S12','S14','S16'])

    # Long physical paths remain in an appendix so sources are actually traceable offline.
    for start,end in [(1,8),(8,15),(15,21)]:
        ids=[f'S{i:02d}' for i in range(start,end)]
        rows=[]
        for k in ids:
            path=FILES[k]
            rows.append([k,esc(path),sha(ROOT/path)[:12]])
        slide('PHỤ LỤC E · NGUỒN',f'Chỉ mục nguồn {ids[0]}–{ids[-1]}','Mã nguồn ở chân mỗi slide trỏ tới hồ sơ thật trong workspace; SHA rút gọn để đối chiếu.',
          table(['ID','Đường dẫn tương đối từ gốc dự án','SHA-256 đầu'],rows,'sources compact')+'<p class="small muted">Số đo được đọc từ artifact đã hoàn tất. Source manifest của bản PDF lưu hash đầy đủ; không chỉnh sửa run lịch sử để khớp báo cáo.</p>',
          'Bản báo cáo hợp nhất biên soạn 13/12/2026; kết quả thí nghiệm mới nhất trong tài liệu là v126/v127 ngày 10/12/2026.', ids)

    document=['<!doctype html><html lang="vi"><head><meta charset="utf-8"><title>DACN · Báo cáo E3–E4</title><style>'+CSS+'</style></head><body>']
    for i,s in enumerate(slides,1):
        heading='' if not s['title'] else f'<div class="heading"><h1>{s["title"]}</h1><div class="subtitle">{s["subtitle"]}</div></div>'
        take='' if not s['takeaway'] else '<div class="takeaway">'+s['takeaway']+'</div>'
        document.append(f'<section class="slide {s["cls"]}" data-index="{i}"><div class="top"><span class="brand">DACN TRAFFIC COLLISION</span><span class="section">{s["section"]}</span></div>{heading}<div class="body">{s["body"]}</div>{take}<div class="footer"><span class="source">Nguồn: '+', '.join(s['sources'])+' · E3 → E4 · Biên soạn 13/12/2026</span>'+f'<span class="page">{i:02d} / {len(slides):02d}</span></div></section>')
    document.append('</body></html>')
    (draft/'presentation.html').write_text('\n'.join(document),encoding='utf-8')
    manifest=dict(title='Báo cáo nghiên cứu hợp nhất E3–E4',slides=len(slides),compiled_at=datetime.now(timezone(timedelta(hours=7))).isoformat(),latest_experiment_date='2026-12-10',sources={k:dict(path=p,sha256=sha(ROOT/p)) for k,p in FILES.items()},source_hashes_before={p:sha(ROOT/p) for p in FILES.values()},slide_index=[{k:v for k,v in s.items() if k!='body'} for s in slides],scope='Document-only; no training, inference, feature extraction, or video decoding; historical metrics unchanged; source-bound tables and validation-locked profiles.',export_pdf='docs/SLIDE_BAO_CAO_E3_E4_v129.pdf')
    (draft/'source_manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    return manifest


async def render(draft:Path):
    from playwright.async_api import async_playwright
    pdf=draft/'SLIDE_BAO_CAO_E3_E4_v129.pdf'
    async with async_playwright() as p:
        browser=await p.chromium.launch(executable_path='C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe',headless=True,args=['--disable-gpu','--disable-background-networking','--no-first-run'])
        page=await browser.new_page(viewport={'width':1600,'height':900},device_scale_factor=1)
        await page.goto((draft/'presentation.html').resolve().as_uri(),wait_until='load')
        await page.evaluate('document.fonts.ready')
        issues=await page.evaluate('''() => {
          const issues=[];
          for(const s of document.querySelectorAll('.slide')) {
            const sr=s.getBoundingClientRect(); const idx=s.dataset.index;
            for(const el of s.querySelectorAll('h1,h3,p,li,table,figure,.card,.metric,.takeaway,.body,.footer,.barrow,.sources td')) {
              const r=el.getBoundingClientRect();
              if(r.bottom>sr.bottom+1 || r.right>sr.right+1 || r.left<sr.left-1) issues.push({slide:idx,kind:'outside_slide',tag:el.className||el.tagName,text:el.textContent.slice(0,95),r:{left:r.left-sr.left,top:r.top-sr.top,right:r.right-sr.left,bottom:r.bottom-sr.top}});
              if(el.classList.contains('body') && el.scrollHeight>el.clientHeight+2) issues.push({slide:idx,kind:'body_overflow',scroll:el.scrollHeight,client:el.clientHeight});
            }
            const body=s.querySelector('.body'),foot=s.querySelector('.takeaway')||s.querySelector('.footer');
            if(body.getBoundingClientRect().bottom>foot.getBoundingClientRect().top+1)issues.push({slide:idx,kind:'body_footer_overlap'});
          }
          return issues;
        }''')
        await page.pdf(path=str(pdf),width='1600px',height='900px',print_background=True,prefer_css_page_size=True,display_header_footer=False)
        await browser.close()
    import fitz
    from PIL import Image,ImageDraw,ImageFont
    doc=fitz.open(pdf)
    manifest=json.loads((draft/'source_manifest.json').read_text(encoding='utf-8'))
    assert len(doc)==manifest['slides'],(len(doc),manifest['slides'])
    # Chromium rounds CSS page height to printer units (675.12pt here).
    # Normalize the blank page-edge sliver, never rescale or rasterize the content.
    native_page_size=[doc[0].rect.width,doc[0].rect.height]
    for page in doc:
        assert abs(page.rect.width-1200)<0.5 and abs(page.rect.height-675)<0.5
        page.set_mediabox(fitz.Rect(0,0,1200,675))
    doc.set_toc([[1,f'{i+1:02d} · '+(s['title'] or 'Phát hiện va chạm từ CCTV · Từ E3 đến E4'),i+1] for i,s in enumerate(manifest['slide_index'])])
    doc.set_metadata({'title':'DACN TrafficCollision · Báo cáo nghiên cứu hợp nhất E3–E4','author':'DACN TrafficCollision','subject':'E3 v033, E4a–E4d, B0 hard-negative, v126 và Fusion v127; số liệu thực nghiệm và giới hạn','keywords':'CCTV, traffic collision, E3, E4, Strict Event F1, Cohort C, new226','creator':'DACN source-bound report builder'})
    normalized=draft/'normalized.pdf'
    doc.save(normalized,garbage=3,deflate=True);doc.close()
    os.replace(normalized,pdf)
    doc=fitz.open(pdf)
    assert all(abs(p.rect.width/p.rect.height-16/9)<1e-6 for p in doc)
    texts=[p.get_text() for p in doc]
    assert all(len(t)>120 for t in texts)
    assert '\ufffd' not in ''.join(texts),'Replacement character in extracted PDF text'
    assert '56,76' in ''.join(texts) and '53,47' in ''.join(texts) and '2,52' in ''.join(texts)
    assert all(sha(ROOT/p)==v for p,v in manifest['source_hashes_before'].items()),'A source changed during document generation'
    preview=draft/'previews';preview.mkdir(exist_ok=True)
    thumbw,thumbh=400,225
    font=ImageFont.truetype('C:/Windows/Fonts/arial.ttf',17)
    for start in range(0,len(doc),12):
        chunk=list(range(start,min(start+12,len(doc))))
        montage=Image.new('RGB',(4*thumbw,3*(thumbh+29)),(222,229,235));draw=ImageDraw.Draw(montage)
        for j,i in enumerate(chunk):
            pix=doc[i].get_pixmap(matrix=fitz.Matrix(thumbw/doc[i].rect.width,thumbw/doc[i].rect.width),alpha=False)
            im=Image.frombytes('RGB',[pix.width,pix.height],pix.samples)
            x=(j%4)*thumbw;y=(j//4)*(thumbh+29)
            montage.paste(im,(x,y));draw.text((x+9,y+thumbh+4),f'{i+1:02d}',font=font,fill=(25,45,65))
        montage.save(preview/f'montage_{start+1:02d}.jpg',quality=90)
    for i in [0,8,9,14,15,20,22,25,26,27,28,len(doc)-1]:
        if i<len(doc):doc[i].get_pixmap(matrix=fitz.Matrix(1,1),alpha=False).save(preview/f'slide_{i+1:02d}.png')
    qa=dict(status='PASS' if not issues else 'LAYOUT_REVIEW_REQUIRED',slides=len(doc),aspect_ratio='16:9',native_chromium_page_size_pt=native_page_size,normalized_page_size_pt=[1200,675],pdf_text_extractable=True,vietnamese_replacement_characters=0,source_hashes_preserved=True,layout_issues=issues,pdf_sha256=sha(pdf),pdf_bytes=pdf.stat().st_size,local_work='Lightweight document parsing, typesetting and browser PDF export only; GPU disabled. No ML/video computation.',preview_directory=str(preview))
    (draft/'qa_report.json').write_text(json.dumps(qa,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(qa,ensure_ascii=False,indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--draft-dir',type=Path,required=True)
    args=parser.parse_args();draft=args.draft_dir.resolve()
    if draft.is_relative_to(ROOT.resolve()):raise ValueError('Draft/browser state must be outside OneDrive workspace')
    build(draft)
    asyncio.run(render(draft))
