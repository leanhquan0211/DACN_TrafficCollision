import { useEffect, useRef, useState } from 'react'
import { useApi } from './api'

const branches = ['B0', 'B1', 'B2'] as const
type Branch = typeof branches[number]
const layers = {
  B0: ['B0', 'Frame có vùng B0 vượt ngưỡng'],
  B1: ['B1', 'Frame bộ lọc thời gian đang bật'],
  tracking: ['Tracking', 'Frame có ít nhất một track phương tiện'],
  candidate: ['Cặp ứng viên', 'Frame có cặp xe được đưa vào luật chuyển động'],
  motion: ['Điểm luật cao', 'Frame có cặp đạt ngưỡng điểm B2 trước khi qua FSM'],
  B2: ['B2 sau FSM', 'Frame B2.active bật: có cặp điểm cao và đã được FSM xác nhận'],
  confirm: ['Xác nhận cặp', 'Mốc AlertFSM phát xác nhận theo cặp, tái hiện từ cache'],
  fusion: ['Cảnh báo video', 'Mốc cảnh báo theo cấu hình fusion đã chạy trên video'],
} as const
type Layer = keyof typeof layers
type RangeLayer = Exclude<Layer, 'confirm' | 'fusion'>
type Box = { bbox_xyxy: number[]; confidence: number }
type Track = { track_id: number; class_name: string; bbox_norm: number[] }
type Pair = { track_ids: number[]; motion_score: number }
export type RegionEdge = { region_id: number; bbox: Box; label: string; anchor: string }
export type Association = {
  status: 'confirmed' | 'unconfirmed_local_tracks' | 'tracking_insufficient' | 'region_missing'
  region: { frame: number; confidence: number; bbox_norm: number[] } | null
  track_ids?: number[]; track_boxes?: number[][]; motion_score?: number
}
const associationStatus = {
  confirmed: 'Cặp B2 khớp vùng B0', unconfirmed_local_tracks: 'Có track trong vùng, cặp chưa xác nhận',
  tracking_insufficient: 'Thiếu track trong vùng · giữ tín hiệu B1 khi có',
  region_missing: 'Thiếu vùng B0 gần mốc · giữ tín hiệu B1 khi có',
}
export type Alert = {
  id: number; frame_index: number; timestamp_s: number; sources: string[]; trigger_sources: string[]
  image: string; clip: string; clip_alert_offset_s: number; last_signal_frame: number
  trigger: { B1?: { ema_score: number; boxes_at_frame: Box[] }; B2?: { active_pairs: Pair[] } }
}
export type AnalysisReport = {
  events: Alert[]; active_frames: Record<Branch, number>; b1_method: string; fusion: string
  frames: number; presentation_fps: number; source: string
  b0_policy: { prediction_confidence: number }
}
type Timeline = {
  timestamps: number[]; ranges: Record<RangeLayer, [number, number][]>; chunk_size: number
  pair_confirmations: [number, number][]; layer_frame_counts: Record<RangeLayer, number>
  source_available: boolean
  browser_preview?: boolean
  review?: { count: number | null; label: string; first_frame?: number; last_frame?: number }
}
type Prediction = {
  frame_index: number; timestamp_s: number; tracks: Track[]
  B0: { active: boolean; boxes: Box[]; max_confidence: number }
  B1: { active: boolean; ema_score: number }
  B2: { active: boolean; active_pairs: Pair[] }
}
type Segment = { first_frame: number; rows: Prediction[] }

const tabs = [
  ['source', 'Video gốc'], ['overlay', 'Video có annotation'],
  ['image', 'Frame bằng chứng'], ['clip', 'Clip bằng chứng'],
] as const
type Mode = typeof tabs[number][0]

export function frameAt(timestamps: number[], timestamp: number) {
  let low = 0
  let high = timestamps.length
  while (low < high) {
    const middle = (low + high) >>> 1
    if (timestamps[middle] <= timestamp + 0.000002) low = middle + 1
    else high = middle
  }
  return Math.max(0, low - 1)
}

function Overlay({ row, size, visible, threshold, association, regions }: {
  row: Prediction; size: [number, number]; visible: Record<Branch, boolean>; threshold: number; association?: Association;
  regions?: RegionEdge[]
}) {
  const [width, height] = size
  const pairs = row.B2.active_pairs
  const activeIds = new Set(pairs.flatMap(pair => pair.track_ids))
  const tracks = new Map(row.tracks.map(track => [track.track_id, track]))
  const center = (track: Track) => [
    (track.bbox_norm[0] + track.bbox_norm[2]) * width / 2,
    (track.bbox_norm[1] + track.bbox_norm[3]) * height / 2,
  ]
  const font = Math.max(12, width * 0.014)
  const scaled = (box: number[]) => box.map((value, index) => value * (index % 2 ? height : width))
  const rectangle = (box: number[], label: string, color: string, key: string | number) => {
    const [x1, y1, x2, y2] = box
    if (box.length !== 4 || !box.every(Number.isFinite) || x1 >= x2 || y1 >= y2) return null
    return <g key={key} data-prediction={key}>
      <rect x={x1} y={y1} width={x2 - x1} height={y2 - y1} fill="none"
        stroke={color} strokeWidth={2} vectorEffect="non-scaling-stroke"/>
      <text x={x1 + 2} y={Math.max(font, y1 - 4)} fill={color}>{label}</text>
    </g>
  }
  return <svg className="analysis-overlay" viewBox={`0 0 ${width} ${height}`} aria-hidden="true" fontSize={font}
      data-frame={row.frame_index}>
    {visible.B2 && row.tracks.map(track => rectangle(
      track.bbox_norm.map((value, index) => value * (index % 2 ? height : width)),
      `ID ${track.track_id} · ${track.class_name}`, activeIds.has(track.track_id) ? '#ffd677' : '#6ce2e1', track.track_id,
    ))}
    {visible.B2 && pairs.map(pair => {
      const a = tracks.get(pair.track_ids[0])
      const b = tracks.get(pair.track_ids[1])
      if (!a || !b) return null
      const [x1, y1] = center(a)
      const [x2, y2] = center(b)
      return <g key={pair.track_ids.join('-')}>
        <line x1={x1} y1={y1} x2={x2} y2={y2} stroke="#ffd677" strokeWidth={2} vectorEffect="non-scaling-stroke"/>
        <text x={(x1 + x2) / 2} y={(y1 + y2) / 2} fill="#ffd677">{pair.motion_score.toFixed(2)}</text>
      </g>
    })}
    {visible.B0 && row.B0.boxes.filter(box => box.confidence > threshold).map((box, index) =>
      rectangle(box.bbox_xyxy, `B0 ${box.confidence.toFixed(2)}`, '#ff9187', `b0-${index}`))}
    {visible.B0 && association?.region && rectangle(scaled(association.region.bbox_norm),
      `Vùng B0 · frame ${association.region.frame}`, '#d6fb91', 'spatial-region')}
    {visible.B2 && association?.track_boxes?.map((box, index) => rectangle(scaled(box),
      `ID ${association.track_ids?.[index]} · B2`, '#d6fb91', `spatial-track-${index}`))}
    {visible.B0 && regions?.map(region => rectangle(region.bbox.bbox_xyxy,
      `Vùng #${region.region_id} · ${region.bbox.confidence.toFixed(2)}`, '#be9dff', `region-${region.region_id}`))}
  </svg>
}

export function AnalysisPlayback({ url, report, initialFrame = 0, associations, regionFrames }: {
  url: string; report: AnalysisReport; initialFrame?: number; associations?: Record<string, Association>;
  regionFrames?: Record<string, RegionEdge[]>
}) {
  const { data: timeline, error: timelineError, refresh: retryTimeline } = useApi<Timeline>(url + '/timeline', 0, true, 12000)
  const [mode, setMode] = useState<Mode>('overlay')
  const [chosen, setChosen] = useState<number>()
  const startFrame = Number.isInteger(initialFrame) && initialFrame >= 0 && initialFrame < report.frames ? initialFrame : 0
  const [frame, setFrame] = useState(startFrame)
  const association = associations?.[String(frame)]
  const regions = regionFrames?.[String(frame)]
  const [size, setSize] = useState<[number, number] | null>(null)
  const [duration, setDuration] = useState<number>()
  const [mediaError, setMediaError] = useState('')
  const [mediaState, setMediaState] = useState<'loading' | 'buffering' | 'ready' | 'error'>('loading')
  const [attempt, setAttempt] = useState(0)
  const [visible, setVisible] = useState({ B0: true, B1: true, B2: true })
  const [hiddenLayers, setHiddenLayers] = useState<Layer[]>([])
  const player = useRef<HTMLVideoElement>(null)
  const target = useRef(0)
  const openedDeepLink = useRef(false)
  const alert = report.events.find(event => event.id === chosen) ?? report.events[0]
  const sourceMode = mode === 'source' || mode === 'overlay'
  const activeMedia = sourceMode ? url + '/source' : mode === 'clip' && alert ? url + '/' + alert.clip : null
  const stamps = timeline?.timestamps
  const chunk = Math.floor(frame / (timeline?.chunk_size ?? 120))
  const { data: segment, error: predictionError, refresh: retryPredictions } = useApi<Segment>(
    url + '/predictions?chunk=' + chunk, 0, Boolean(stamps), 12000,
  )
  const row = segment?.rows[frame - segment.first_frame]
  const current = row?.frame_index === frame ? row : undefined
  const nominalEnd = (stamps?.at(-1) ?? 0) + 1 / report.presentation_fps
  const end = Math.max(duration ?? 0, nominalEnd)
  const time = stamps?.[frame] ?? 0
  const reviewStart = timeline?.review?.first_frame
  const reviewEnd = timeline?.review?.last_frame
  const percent = (value: number) => Math.min(100, Math.max(0, 100 * value / end))

  useEffect(() => {
    if (!startFrame || !stamps || openedDeepLink.current) return
    openedDeepLink.current = true
    target.current = stamps[startFrame] + .0005
    setFrame(startFrame)
    const video = player.current
    if (video && video.readyState >= 1) video.currentTime = target.current
  }, [startFrame, stamps])

  useEffect(() => {
    const video = player.current
    if (!sourceMode || !video || !stamps) return
    let callback = 0
    // Trình duyệt có rVFC lấy PTS của hình thực sự được trình chiếu.
    const sync = (mediaTime: number) => {
      target.current = mediaTime
      setFrame(frameAt(stamps, mediaTime))
    }
    const loop: VideoFrameRequestCallback = (_, meta) => {
      if (!video.seeking) sync(meta.mediaTime)
      callback = video.requestVideoFrameCallback(loop)
    }
    const onMediaTime = () => sync(video.currentTime)
    const supported = typeof video.requestVideoFrameCallback === 'function'
    if (supported) callback = video.requestVideoFrameCallback(loop)
    else video.addEventListener('timeupdate', onMediaTime)
    return () => {
      if (supported) video.cancelVideoFrameCallback(callback)
      else video.removeEventListener('timeupdate', onMediaTime)
    }
  }, [sourceMode, stamps, attempt])

  useEffect(() => {
    if (!activeMedia || (mediaState !== 'loading' && mediaState !== 'buffering')) return
    const timeout = window.setTimeout(() => {
      setMediaError('Video chưa phản hồi sau 12 giây. Thử tải lại hoặc kiểm tra kết nối dashboard local.')
      setMediaState('error')
    }, 12000)
    return () => window.clearTimeout(timeout)
  }, [activeMedia, mediaState, attempt])

  function ready() {
    setMediaError('')
    setMediaState('ready')
  }

  function buffering() {
    setMediaState(state => state === 'error' || state === 'loading' ? state : 'buffering')
  }

  function failed(video: HTMLVideoElement) {
    const message = video.error?.code === 3 ? 'Trình duyệt gặp lỗi khi giải mã khung hình.'
      : video.error?.code === 4 ? 'Trình duyệt không mở được nguồn MP4. Kiểm tra file nguồn và phiên bản dashboard đang chạy.'
      : 'Kết nối đọc video bị gián đoạn.'
    setMediaError(message)
    setMediaState('error')
  }

  function changeMode(next: Mode) {
    if ((next === 'source' || next === 'overlay') !== sourceMode || (!sourceMode && mode !== next)) {
      setMediaError('')
      setMediaState('loading')
    }
    setMode(next)
  }

  function retryMedia() {
    setMediaError('')
    setMediaState('loading')
    setAttempt(value => value + 1)
  }

  function seek(index: number, knownTimestamp = stamps?.[index]) {
    if (knownTimestamp === undefined) return
    const next = stamps?.[index + 1] ?? knownTimestamp + 1 / report.presentation_fps
    // Tua vào trong khoảng trình chiếu để tránh làm tròn về mẫu trước.
    target.current = knownTimestamp + Math.min(0.001, next - knownTimestamp) / 2
    setFrame(index)
    if (!sourceMode) changeMode('overlay')
    const video = player.current
    if (video) {
      video.pause()
      if (video.readyState >= 1) {
        buffering()
        video.currentTime = target.current
      }
    }
  }

  function choose(event: Alert) {
    setChosen(event.id)
    if (timeline?.source_available === false) changeMode('image')
    else seek(event.frame_index, event.timestamp_s)
  }

  return <section className="analysis-workbench" aria-label="Trình phân tích video">
    <div className="panel analysis-main">
      <div className="analysis-media-tabs" role="group" aria-label="Chế độ xem">
        {tabs.map(([key, label]) => <button key={key} type="button" className="button secondary"
          aria-pressed={mode === key} disabled={(key === 'image' || key === 'clip') && !alert}
          onClick={() => changeMode(key)}>{label}</button>)}
      </div>
      {sourceMode && <div className="analysis-stage">
        <div className="analysis-video-layer">
          <video key={attempt} ref={player} src={url + '/source'} controls playsInline preload="metadata" aria-label="Video nguồn"
            onLoadedMetadata={event => {
              const video = event.currentTarget
              setSize([video.videoWidth, video.videoHeight])
              if (Number.isFinite(video.duration)) setDuration(video.duration)
              ready()
              if (target.current > 0) video.currentTime = target.current
            }}
            onCanPlay={ready} onPlaying={ready} onWaiting={buffering} onStalled={buffering}
            onError={event => failed(event.currentTarget)}
            onSeeked={ready}
            onSeeking={event => {
              buffering()
              target.current = event.currentTarget.currentTime
              if (stamps) setFrame(frameAt(stamps, target.current))
            }}/>
          {mode === 'overlay' && mediaState === 'ready' && current && size && <Overlay row={current} size={size} visible={visible}
            threshold={report.b0_policy.prediction_confidence} association={association} regions={regions}/>}
        </div>
      </div>}
      {mode === 'image' && alert && <div className="analysis-stage"><img src={url + '/' + alert.image}
        alt={`Ảnh bằng chứng · frame ${alert.frame_index}`}/></div>}
      {mode === 'clip' && alert && <div className="analysis-stage"><video key={alert.clip + attempt}
        src={url + '/' + alert.clip} controls playsInline preload="metadata" aria-label="Clip bằng chứng"
        onLoadedMetadata={ready} onCanPlay={ready} onPlaying={ready} onSeeked={ready}
        onWaiting={buffering} onStalled={buffering} onSeeking={buffering}
        onError={event => failed(event.currentTarget)}/></div>}
      {activeMedia && (mediaState === 'loading' || mediaState === 'buffering') &&
        <p role="status">{mediaState === 'loading' ? 'Đang mở video…' : 'Đang đọc đoạn video…'}</p>}
      {sourceMode && timeline?.browser_preview &&
        <p>Bản phát H.264 giữ thời điểm từng frame của video nguồn.</p>}
      {activeMedia && mediaState === 'error' && <div className="analysis-media-error">
        <p role="alert">{sourceMode && timeline?.source_available === false ? 'Thiếu MP4 nguồn có SHA khớp lượt phân tích.' : mediaError}</p>
        <button className="button secondary" type="button" onClick={retryMedia}>Thử lại video</button>
      </div>}
      {(timelineError || predictionError) && <div className="analysis-media-error">
        <p role="alert">Dữ liệu overlay: {timelineError || predictionError}</p>
        <button className="button secondary" onClick={timelineError ? retryTimeline : retryPredictions}>Thử lại overlay</button>
      </div>}
      {mode === 'overlay' && <div className="analysis-overlay-controls" role="group" aria-label="Lớp dự đoán">
        {branches.map(key => <label key={key}><input type="checkbox" checked={visible[key]}
          onChange={event => setVisible({ ...visible, [key]: event.target.checked })}/>{key}</label>)}
        {visible.B1 && <span>B1 {report.b1_method === 'ema' ? 'EMA' : '3-trong-5'} · {current ? current.B1.active ? 'Bật' : 'Tắt' : timelineError || predictionError ? 'Thiếu dữ liệu' : 'Đang đọc'}{
          report.b1_method === 'ema' && current ? ` · ${current.B1.ema_score.toFixed(2)}` : ''}{
          current?.B1.active && !current.B0.active ? ' · duy trì từ các frame trước' : ''}</span>}
        {visible.B2 && <span title="Số cặp đã qua FSM ở đúng frame đang xem, khác tổng video">B2 · {current ? `${current.B2.active_pairs.length} cặp đang bật ở frame này` : timelineError || predictionError ? 'Thiếu dữ liệu' : 'Đang đọc'}</span>}
        {visible.B0 && <span>B0 vẽ vùng trên ngưỡng {report.b0_policy.prediction_confidence.toFixed(2)}</span>}
      </div>}
      {association && mode === 'overlay' && <p data-spatial-status={association.status}>
        Xác nhận theo vùng · {associationStatus[association.status]}
        {association.track_ids && ` · ID ${association.track_ids.join(' / ')} · điểm luật ${association.motion_score?.toFixed(2)}`}.
        {' '}Dữ liệu replay tại frame {frame}.
      </p>}
      {regions?.length && mode === 'overlay' ? <p data-region-edges={regions.length}>
        Cạnh theo vùng tại frame {frame} · {regions.map(r => `#${r.region_id}`).join(' / ')}.
      </p> : null}
      {(mode === 'image' || mode === 'clip') && alert &&
        <p>Frame {alert.frame_index} trên video nguồn{mode === 'clip' && ` · mốc trong clip ${alert.clip_alert_offset_s.toFixed(2)} s`}.</p>}
      {timeline && stamps && <div className="analysis-timeline">
        <div className="analysis-timeline-heading"><h2>Tín hiệu theo thời gian</h2>
          <span>{time.toFixed(3)} s · Frame {frame} / {report.frames - 1}</span></div>
        <details className="analysis-layer-filter"><summary>Lọc và giải thích các lớp timeline</summary>
          <div className="analysis-overlay-controls">{(Object.keys(layers) as Layer[]).map(key =>
            <label key={key} title={layers[key][1]}>
              <input type="checkbox" checked={!hiddenLayers.includes(key)}
                onChange={() => setHiddenLayers(items => items.includes(key) ? items.filter(item => item !== key) : [...items, key])}/>
              {layers[key][0]} · {key === 'fusion' ? report.events.length + ' mốc' :
                key === 'confirm' ? timeline.pair_confirmations.reduce((sum, [, count]) => sum + count, 0) + ' lượt' :
                  timeline.layer_frame_counts[key] + ' frame'}
            </label>)}</div>
        </details>
        {(Object.keys(timeline.ranges) as RangeLayer[])
          .sort((a,b) => Object.keys(layers).indexOf(a) - Object.keys(layers).indexOf(b))
          .filter(key => !hiddenLayers.includes(key)).map(key => <div className="analysis-track-row" key={key}>
          <strong title={layers[key][1]}>{layers[key][0]} <small>{timeline.layer_frame_counts[key]}</small></strong>
          <div className="analysis-track" aria-label={`${layers[key][0]}: ${timeline.layer_frame_counts[key]} frame bật`}>
            {timeline.ranges[key].map(([first, last]) => <button type="button" tabIndex={-1}
              className={`analysis-span analysis-${key.toLowerCase()}`} key={first}
              style={{ left: `${percent(stamps[first])}%`, width: `${percent(stamps[last] ?? end) - percent(stamps[first])}%` }}
              title={`${key} · Frame ${first}–${last - 1}`} onClick={() => seek(first)}/>)}
            <i className="analysis-playhead" style={{ left: `${percent(time)}%` }}/>
          </div>
        </div>)}
        {!hiddenLayers.includes('confirm') && <div className="analysis-track-row">
          <strong title={layers.confirm[1]}>{layers.confirm[0]}</strong>
          <div className="analysis-track">
            {timeline.pair_confirmations.map(([index, count]) => <button key={index} type="button" tabIndex={-1}
              className="analysis-marker analysis-pair-marker" style={{ left: `${percent(stamps[index])}%` }}
              title={`Frame ${index} · FSM xác nhận ${count} cặp`} onClick={() => seek(index)}/>)}
            <i className="analysis-playhead" style={{ left: `${percent(time)}%` }}/>
          </div>
        </div>}
        {!hiddenLayers.includes('fusion') && <div className="analysis-track-row">
          <strong title={layers.fusion[1]}>{layers.fusion[0]}</strong>
          <div className="analysis-track analysis-alert-track">
            {report.events.map(event => <button type="button" key={event.id} className="analysis-marker"
              style={{ left: `${percent(event.timestamp_s)}%` }} onClick={() => choose(event)}
              aria-label={`Tua tới cảnh báo frame ${event.frame_index}`}
              aria-pressed={event.id === alert?.id} title={`Frame ${event.frame_index}`}/>)}
            <i className="analysis-playhead" style={{ left: `${percent(time)}%` }}/>
          </div>
        </div>}
        {reviewStart !== undefined && reviewEnd !== undefined && stamps[reviewStart] !== undefined &&
          <div className="analysis-track-row">
            <strong>Nhãn</strong>
            <div className="analysis-track">
              <button type="button" className="analysis-span analysis-review"
                aria-label={`Nhãn nguồn, frame ${reviewStart}–${reviewEnd}`}
                title={`Nhãn nguồn · Frame ${reviewStart}–${reviewEnd}`}
                style={{ left: `${percent(stamps[reviewStart])}%`,
                  width: `${percent(stamps[reviewEnd + 1] ?? end) - percent(stamps[reviewStart])}%` }}
                onClick={() => seek(reviewStart)}/>
              <i className="analysis-playhead" style={{ left: `${percent(time)}%` }}/>
            </div>
          </div>}
        <label className="analysis-seek">Tua theo frame
          <input type="range" min={0} max={stamps.length - 1} value={frame}
            onChange={event => seek(Number(event.target.value))}/>
        </label>
      </div>}
    </div>
    <aside className="panel analysis-sidebar">
      <h2>Cảnh báo đã gom <span>{report.events.length}</span></h2>
      <p className="analysis-file">{report.source}</p>
      <p>{report.presentation_fps.toFixed(2)} FPS · {report.fusion.toUpperCase()} · B1 {report.b1_method}</p>
      <dl className="analysis-counts">{branches.map(key => <div key={key}><dt>{key} bật</dt><dd>{report.active_frames[key]} frame</dd></div>)}</dl>
      <p>Tai nạn theo nhãn: <strong>{timeline?.review?.count ?? 'Chưa xác định'}</strong>
        {timeline?.review && <><br/>{timeline.review.label}</>}</p>
      {alert ? <>
        <ol className="analysis-alert-list" aria-label="Danh sách cảnh báo">
          {report.events.map(event => <li key={event.id}>
            <button type="button" className="button secondary" aria-pressed={event.id === alert.id} onClick={() => choose(event)}>
              <strong>{event.timestamp_s.toFixed(3)} s</strong>
              <span>Frame {event.frame_index} · {event.trigger_sources.join(' + ')}</span>
            </button>
          </li>)}
        </ol>
        <div className="analysis-event-detail">
          <h3>Cảnh báo {alert.id}</h3>
          <p>Kích hoạt bởi {alert.trigger_sources.join(' + ')}. Nhánh tham gia: {alert.sources.join(' + ')}.
            Tín hiệu cuối tại frame {alert.last_signal_frame}.</p>
          {alert.trigger.B1 && <p>B1 · {report.b1_method === 'ema' && `EMA ${alert.trigger.B1.ema_score.toFixed(2)} · `}
            {alert.trigger.B1.boxes_at_frame.length ? 'Confidence B0: ' +
              alert.trigger.B1.boxes_at_frame.map(box => box.confidence.toFixed(2)).join(', ') : 'Frame này không có bbox B0 đạt ngưỡng.'}</p>}
          {alert.trigger.B2 && <p>B2 · {alert.trigger.B2.active_pairs.map(pair =>
            `ID ${pair.track_ids.join('–')}: ${pair.motion_score.toFixed(2)}`).join(' / ')}. Điểm luật là tỷ lệ điều kiện chuyển động thỏa, trên thang 0–1.</p>}
          <a href={url} target="_blank" rel="noreferrer">Mở JSON lượt phân tích</a>
        </div>
      </> : <p>Không có cảnh báo theo cấu hình đã chạy.</p>}
    </aside>
  </section>
}
