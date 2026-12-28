import { useState } from 'react'
import { Link } from 'react-router'
import { useApi } from './api'

type Incident = {
  frame: number; timestamp_s?: number; classification?: string; classification_detail?: string
  reason?: string; delay_frames?: number; alert_frame?: number
  early_lead_frames?: number
}
type Video = {
  id: string; dataset: string; run: string; label: string; role: string; duration_seconds: number
  onset?: number; end?: number | null; scoring_note?: string
  methods: Record<string, { alerts: Incident[]; missed: Incident[]; censored: Incident[]; matches: Incident[] }>
}
type Metrics = {
  tp: number; fn: number; censored: number; recall: number | null; false_alerts: number
  precision?: number | null; f1?: number | null; timed_false_alerts?: number
  false_alerts_per_hour: number | null; duplicates: number; mean_delay_frames: number | null
  labeled_negative_seconds: number
  mean_delay_seconds?: number | null; early_alerts?: number; negative_videos?: number
  point_probes: { video: string; metrics: { tp: number; fn: number; censored_events: number } }[]
}
type Report = {
  total_videos: number; positive_videos: number; negative_videos: number; labeled_events: number
  total_duration_seconds: number; methods: Record<string, Metrics>; videos: Video[]
  failures: Record<string, string>
  evaluation_protocol?: string
  scored_videos?: number; scored_negative_videos?: number; historical_reference_videos?: number
  duplicate_reference_videos?: number
  precision_first?: { b1: string; b2: string; spatial: string | null; proposed: string }
  region_audit?: {method: string; category: string; result: string; count: number}[]
  by_dataset?: Record<string, Record<string, Metrics>>
  false_alert_audit?: {
    cases: { video: string; method: string; frame: number; flags: string[] }[]
    flags: Record<string, number>
    without_scene_edge: { video: string; run: string; frame: number; last_frame: number; reason: string }[]
  }
}
const flagNames: Record<string,string> = {
  short_track_le_4: 'Track mới, ≤4 quan sát', overlap_in_image: 'Hộp chồng trên ảnh',
  motion_change: 'Đổi tốc hoặc hướng', approaching: 'Hai track tiến gần',
  b0_above_threshold: 'B0 vượt ngưỡng', b1_held_without_current_b0: 'B1 duy trì khi B0 tắt',
  no_current_confirmed_pair: 'Thiếu cặp xác nhận tại mốc',
  observation_gap_near_trigger: 'Có gián đoạn quan sát track gần mốc',
  scene_fsm_already_open: 'FSM đang gộp vào đợt mở trước đó',
  scene_edge_missing: 'Có tín hiệu nhưng thiếu cạnh cảnh báo',
  b0_below_threshold: 'Điểm B0 dưới ngưỡng',
  b1_filtered_threshold_peaks: 'B1 lọc các đỉnh điểm B0',
  fusion_no_joint_frame: 'Hai nhánh bật ở các frame khác nhau',
  fusion_missing_branch: 'Thiếu tín hiệu nhánh cần thiết',
  b2_no_candidate_pair: 'B2 thiếu cặp ứng viên',
  b2_no_high_score: 'Điểm luật B2 dưới ngưỡng',
  b2_gate_or_pair_fsm: 'Cặp chưa được B2 xác nhận',
  intersection: 'Hai hộp giao nhau', overlap: 'Hai hộp giao nhau',
  direction_change: 'Đổi hướng', speed_change: 'Đổi tốc độ ảnh',
  motion_gate_below_confirmation: 'Cặp thiếu xác nhận chuyển động',
  image_score_filtered: 'Điểm ảnh qua lọc chưa đủ',
  spatial_no_confirmation: 'Thiếu xác nhận trong vùng nghi va chạm',
  region_opened_early_or_no_new_edge: 'Có tín hiệu vùng nhưng thiếu cạnh mới',
  local_confirmation_missing: 'Thiếu xác nhận theo từng vùng',
}
const regionCategory: Record<string,string> = {
  early: 'Cạnh trước impact', matched: 'TP thời gian', duplicate_proximity: 'Cạnh gần vùng cũ',
  suppressed_boxes: 'Hộp trùng đã gộp', recovered: 'Khôi phục ca SceneAlerts đã mở trước',
  recovered_distinct_region: 'Khôi phục bằng ID vùng khác',
}
const regionResult: Record<string,string> = {
  same_region_at_impact: 'Khớp vùng ở impact', different_region_at_impact: 'Lệch vùng ở impact',
  region_unobserved_at_impact: 'Không quan sát được vùng ở impact',
  ground_truth_region_unavailable: 'Thiếu hộp GT vùng', all: 'Tất cả clip',
}
const spanReasons: Record<string,string> = {
  inside_previous_scene_episode: 'Gộp vào đợt đã mở', and_missing_b1: 'AND thiếu tín hiệu B1',
  b2_not_used_in_fusion: 'Fusion chỉ dùng B1', no_scene_edge_check_grouping: 'Chưa đối chiếu được với mốc fusion',
}
const kinds: Record<string, string> = {
  tp: 'Cảnh báo đúng',
  fp: 'Báo sai đã xác minh', fn: 'Bỏ sót', duplicate: 'Cảnh báo lặp trong khoảng nhãn',
  early: 'Đã bật trước mốc nhãn', censored: 'Sự kiện bị loại khỏi phép tính recall',
  unknown: 'Chưa thể chấm',
  preexisting: 'Đợt đã mở từ trước cửa sổ',
  outside_window_after: 'Sau cửa sổ, chưa có nhãn',
  outside_window_before: 'Trước cửa sổ, chưa có nhãn',
  positive_window_not_scored: 'Ca dương ngoài phạm vi chấm',
}
const format = (value: number | null, digits = 2) => value === null ? 'Chưa thể chấm' :
  new Intl.NumberFormat('vi-VN', { maximumFractionDigits: digits }).format(value)

export function DevelopmentEvaluation() {
  const state = useApi<{ version: string | null; report: Report | null }>('/api/development-evaluation', 15)
  const [source, setSource] = useState('')
  const [clip, setClip] = useState('')
  const [method, setMethod] = useState('')
  const [kind, setKind] = useState('')
  const [flag, setFlag] = useState('')
  const report = state.data?.report
  if (!report) return <section className="panel">
    <h1>Đánh giá development</h1>
    {state.error ? <p role="alert">{state.error}</p> :
      <p>{state.loading ? 'Đang đọc kết quả…' : 'Chưa có báo cáo batch hoàn tất.'}</p>}
  </section>
  const sources = [...new Set(report.videos.map(video => video.dataset))]
  const choices = report.videos.filter(video => !source || video.dataset === source)
  const audit = report.false_alert_audit
  const auditByFrame = new Map(audit?.cases.map(row => [`${row.video}/${row.method}/${row.frame}`, row.flags]))
  const spans = audit?.without_scene_edge.filter(row => choices.some(video => video.id === row.video) &&
    (!clip || clip === row.video)) ?? []
  const results = choices.filter(video => !clip || video.id === clip).flatMap(video =>
    Object.entries(video.methods).filter(([name]) => !method || name === method).flatMap(([name, result]) => {
      const alerts = result.alerts.map(item => ({
        ...item, kind: item.classification_detail ?? item.classification ?? 'unknown',
      }))
      const missed = result.missed.map(item => ({ ...item, kind: 'fn' }))
      const censored = result.censored.map(item => ({ ...item, kind: 'censored' }))
      return [...alerts, ...missed, ...censored].filter(item => !kind || item.kind === kind)
        .map(item => ({ ...item, video, name, flags: auditByFrame.get(`${video.id}/${name}/${item.frame}`) ?? [] }))
    }))
    .filter(row => !flag || row.flags.includes(flag))

  return <section className="analysis-page">
    <h1>Đánh giá development</h1>
    <p>{state.data?.version} · {report.total_videos} video · {format(report.total_duration_seconds)} giây phát ·
      {' '}{report.positive_videos} video có nhãn dương · {report.negative_videos} video âm · {report.labeled_events} ca có chú thích.</p>
    <div className="panel">
      <h2>So sánh các nhánh</h2>
      {report.evaluation_protocol ? <p>{report.evaluation_protocol} · Chấm cạnh cảnh báo trong 0,5 giây từ impact
        hoặc trong khoảng va chạm đã rà. Cảnh báo sớm được ghi riêng. FAR tính theo thời lượng phát các clip âm.
        Bảng điểm dùng {report.scored_videos} clip, gồm {report.scored_negative_videos} clip âm.
        {' '}{report.historical_reference_videos} clip lịch sử và {report.duplicate_reference_videos} clip trùng chỉ để tra cứu.
        Kết quả có nguồn từng dùng train B0.</p> :
        <p>B1 dùng 3-trong-5. Recall chỉ tính ca có khoảng sự kiện đủ điều kiện. Mốc tác động đơn lẻ ACCIDENT được rà riêng.
        Báo sai/giờ dùng các clip âm đã xác minh thời lượng. Dòng «history» là phép thử lịch sử track 0,25 giây trên cùng cache.</p>}
      {audit && !report.evaluation_protocol && <p>Đối chứng mới gồm B1 EMA, B2 yêu cầu cặp tiếp cận có hộp chồng ổn định và B1 đòi B2 đã bật trong 0,25 giây trước. Các dòng đối chứng vẫn dùng cùng protocol.</p>}
      <p>Thời lượng âm dùng để tính báo sai/giờ: {format(Object.values(report.methods)[0]?.labeled_negative_seconds ?? 0)} giây.</p>
      {report.region_audit && <details>
        <summary>Đối chiếu vùng tại impact</summary>
        <p>Giữ cách chấm theo thời gian. Bảng này đếm cạnh và chỉ kiểm vị trí ở frame có hộp nhãn.</p>
        <div className="table-scroll"><table><thead><tr><th>Nhánh</th><th>Loại</th><th>Đối chiếu</th><th>Số</th></tr></thead>
          <tbody>{report.region_audit.map(row => <tr key={[row.method,row.category,row.result].join('/')}>
            <td>{row.method}</td><td>{regionCategory[row.category]}</td><td>{regionResult[row.result]}</td><td>{row.count}</td>
          </tr>)}</tbody></table></div>
      </details>}
      {report.precision_first && <p>Đề xuất Precision-first · {report.precision_first.proposed}.
        {' '}Đối chứng tốt nhất từng nhánh · {report.precision_first.b1} và {report.precision_first.b2}.
        {' '}{report.precision_first.spatial ? 'Fusion đủ điều kiện ở lượt development.' : 'Fusion chưa đạt điều kiện chọn.'}</p>}
      <div className="table-scroll"><table>
        <thead><tr><th>Phương pháp</th><th>Bắt được / Bỏ sót</th><th>Loại khỏi recall</th><th>Recall / P / F1</th>
          <th>Báo sai</th><th>Trong tập tính FAR</th><th>Báo sai/giờ</th><th>Lặp</th><th>Trễ TB (frame)</th>
          {report.evaluation_protocol && <><th>Trễ TB (giây phát)</th><th>Báo sớm</th></>}</tr></thead>
        <tbody>{Object.entries(report.methods).map(([name, row]) => <tr key={name}>
          <th scope="row">{name}</th><td>{row.tp} / {row.fn}</td><td>{row.censored}</td>
          <td>{row.recall === null ? format(null) : [row.recall, row.precision, row.f1].map(value =>
            value == null ? '—' : format(100 * value) + '%').join(' / ')}</td>
          <td>{row.false_alerts}</td><td>{row.timed_false_alerts ?? row.false_alerts}</td>
          <td>{format(row.false_alerts_per_hour)}</td><td>{row.duplicates}</td>
          <td>{format(row.mean_delay_frames)}</td>
          {report.evaluation_protocol && <><td>{format(row.mean_delay_seconds ?? null)}</td>
            <td>{row.early_alerts ?? 0}</td></>}
        </tr>)}</tbody>
      </table></div>
      {!report.evaluation_protocol && <details><summary>Đối chiếu mốc tác động ACCIDENT</summary>
        {Object.entries(report.methods).map(([name, row]) => <p key={name}>{name} · {row.point_probes.map(probe =>
          `${probe.video}: ${probe.metrics.tp ? 'bật đúng mốc' : probe.metrics.censored_events ? 'đã bật qua mốc' : 'không bật đúng mốc'}`
        ).join(' / ') || 'chưa có dữ liệu'}</p>)}
      </details>}
      {report.by_dataset && <details><summary>Kết quả theo nguồn</summary>
        <div className="table-scroll"><table>
          <thead><tr><th>Nguồn</th><th>Phương pháp</th><th>TP / FN</th><th>Số clip âm</th><th>FP (clip âm)</th>
            <th>FP/giờ phát</th><th>Trễ TB (giây phát)</th></tr></thead>
          <tbody>{Object.entries(report.by_dataset).flatMap(([dataset, methods]) =>
            Object.entries(methods).map(([name, row]) => <tr key={dataset+'/'+name}>
              <td>{dataset}</td><td>{name}</td><td>{row.recall === null ? '—' : `${row.tp} / ${row.fn}`}</td>
              <td>{row.negative_videos ?? '—'}</td><td>{row.negative_videos ? row.false_alerts : '—'}</td>
              <td>{format(row.false_alerts_per_hour)}</td>
              <td>{format(row.mean_delay_seconds ?? null)}</td>
            </tr>))}</tbody>
        </table></div>
      </details>}
      <details><summary>Phạm vi chấm các ca dương</summary>
        {report.videos.filter(video => video.label !== 'negative').map(video =>
          <p key={video.id}><Link to={`/analysis?run=${video.run}&frame=${video.onset ?? 0}`}>{video.id}</Link>
            {' · '}{video.scoring_note === 'same_source_event_visual_duplicate' ? 'Bản trùng, ngoài bảng điểm.' :
              video.scoring_note ? 'Clip lịch sử, ngoài bảng điểm.' :
              video.label === 'point' ? `Mốc tác động frame ${video.onset}.` :
              `Khoảng đã rà ${video.onset}–${video.end}. Cảnh báo đang bật qua onset được ghi báo trước riêng.`}</p>)}
      </details>
    </div>
    <div className="panel">
      <h2>Video đã chấm</h2>
      <div className="table-scroll"><table>
        <thead><tr><th>Video</th><th>Nguồn</th><th>Phạm vi nhãn</th><th>Thời lượng</th><th>Mở phân tích</th></tr></thead>
        <tbody>{report.videos.map(video => <tr key={video.id}><th scope="row">{video.id}</th><td>{video.dataset}</td>
          <td>{video.scoring_note === 'same_source_event_visual_duplicate' ? 'Bản trùng đã rà' :
            video.scoring_note ? 'Tham chiếu lịch sử' : video.label === 'negative' ? 'Âm toàn clip' :
            video.label === 'point' ? 'Mốc tác động' : 'Khoảng va chạm'}</td>
          <td>{format(video.duration_seconds)} s</td><td><Link to={`/analysis?run=${video.run}`}>{video.run}</Link></td></tr>)}</tbody>
      </table></div>
    </div>
    <div className="panel">
      <h2>Rà các mốc cảnh báo</h2>
      <p>Mở một mốc để đối chiếu frame nguồn và overlay. Timeline trong lượt gốc dùng cấu hình đã chạy và có thể khác cấu hình replay của bảng này.</p>
      <div className="analysis-controls">
        <label>Nguồn<select aria-label="Nguồn" value={source} onChange={e => {setSource(e.target.value); setClip('')}}>
          <option value="">Tất cả</option>{sources.map(value => <option key={value}>{value}</option>)}</select></label>
        <label>Video<select aria-label="Video" value={clip} onChange={e => setClip(e.target.value)}>
          <option value="">Tất cả</option>{choices.map(value => <option key={value.id}>{value.id}</option>)}</select></label>
        <label>Phương pháp<select aria-label="Phương pháp" value={method} onChange={e => setMethod(e.target.value)}>
          <option value="">Tất cả</option>{Object.keys(report.methods).map(value => <option key={value}>{value}</option>)}</select></label>
        <label>Loại mốc<select aria-label="Loại mốc" value={kind} onChange={e => setKind(e.target.value)}>
          <option value="">Tất cả</option>{Object.entries(kinds).map(([key, value]) => <option value={key} key={key}>{value}</option>)}</select></label>
        {audit && <label>Tín hiệu kích hoạt<select aria-label="Tín hiệu kích hoạt" value={flag} onChange={e => setFlag(e.target.value)}>
          <option value="">Tất cả</option>{Object.entries(audit.flags).map(([key, count]) =>
            <option key={key} value={key}>{flagNames[key] ?? key} ({count})</option>)}</select></label>}
      </div>
      <p>{results.length} mốc theo bộ lọc.</p>
      <div className="table-scroll"><table>
        <thead><tr><th>Video</th><th>Phương pháp</th><th>Loại</th><th>Tín hiệu kích hoạt</th><th>Frame</th></tr></thead>
        <tbody>{results.map((row, index) => <tr key={index}>
          <td>{row.video.id}</td><td>{row.name}</td><td>{kinds[row.kind] ?? row.kind}</td>
          <td>{row.flags.length ? row.flags.map(key => flagNames[key] ?? key).join(', ') : row.reason ?
            (flagNames[row.reason] ?? row.reason) :
            'early_lead_frames' in row && typeof row.early_lead_frames === 'number'
              ? `Báo trước ${row.early_lead_frames} frame` : '—'}</td>
          <td><Link to={`/analysis?run=${row.video.run}&frame=${row.frame}${report.precision_first || report.region_audit
            ? `&evaluation=${state.data?.version}&method=${encodeURIComponent(row.name)}` : ''}`}>{row.frame}</Link></td>
        </tr>)}</tbody>
      </table></div>
      {audit && <a className="text-button" href={`/api/development-evaluation/${state.data?.version}/false-alert-details`}>
        Tải log đầy đủ score, bbox và FSM</a>}
    </div>
    {audit && <details className="panel">
      <summary>B2 bật nhưng không có mốc cảnh báo mới · {spans.length} đoạn theo bộ lọc nguồn/video</summary>
      <div className="table-scroll"><table>
        <thead><tr><th>Video</th><th>Frame</th><th>Lý do</th></tr></thead>
        <tbody>{spans.map(row => <tr key={row.run + ':' + row.frame}><td>{row.video}</td>
          <td><Link to={`/analysis?run=${row.run}&frame=${row.frame}`}>{row.frame}–{row.last_frame}</Link></td>
          <td>{spanReasons[row.reason] ?? row.reason}</td></tr>)}</tbody>
      </table></div>
    </details>}
    {Object.keys(report.failures).length > 0 && <div className="panel" role="alert">
      <h2>Lượt bị bỏ qua</h2><ul>{Object.entries(report.failures).map(([name, reason]) => <li key={name}>{name}: {reason}</li>)}</ul>
    </div>}
  </section>
}
