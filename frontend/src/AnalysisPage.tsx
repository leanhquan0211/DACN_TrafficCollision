import { useState, type FormEvent } from 'react'
import { useSearchParams } from 'react-router'
import { useApi } from './api'
import { AnalysisPlayback, type AnalysisReport, type Association, type RegionEdge } from './AnalysisPlayback'

const reviewClasses: Record<string, string> = {
  tp: 'cảnh báo đúng', fp: 'báo sai', fn: 'bỏ sót',
  early: 'cảnh báo sớm', preexisting: 'đợt đã mở trước',
}

type Run = {
  version: string
  source?: string
  stage: string
  frames_done?: number
  frames_total?: number
  evidence_done?: number
  evidence_total?: number
  error?: string
  result?: AnalysisReport
}

const endpoint = '/api/analysis/runs'
const requiredProtocol = 3
const stages: Record<string, string> = {
  starting: 'Đang khởi động', loading: 'Đang nạp mô hình và đọc video',
  inference: 'Đang xử lý video', evidence: 'Đang lưu bằng chứng',
  preview: 'Đang chuẩn bị bản phát',
  completed: 'Đã hoàn tất', failed: 'Phân tích thất bại', untracked: 'Đọc tiến độ đã lưu',
}

export function AnalysisPage() {
  const diagnostics = useApi<{ protocol: number }>('/api/analysis/diagnostics', 0, true, 8000)
  const [query, setQuery] = useSearchParams()
  const videos = useApi<{ videos: string[] }>('/api/analysis/videos')
  const runs = useApi<{ runs: Run[] }>(endpoint, 5)
  const [selectedVideo, setVideo] = useState('')
  const [fusion, setFusion] = useState('or')
  const [method, setMethod] = useState('3-of-5')
  const [sending, setSending] = useState(false)
  const [submitError, setSubmitError] = useState('')
  const video = selectedVideo || videos.data?.videos[0] || ''
  const version = query.get('run') || runs.data?.runs[0]?.version || ''
  const initialFrame = Number(query.get('frame') || 0)
  const evaluation = query.get('evaluation')
  const replayMethod = query.get('method') ?? ''
  const replay = useApi<{ version: string; spatial_frames: Record<string, Association>;
    truth: { label: string; onset: number | null; end: number | null };
    cases: { frame: number; classification: string }[];
    region_frames?: Record<string, RegionEdge[]>;
    pair_review?: { status: string; onset: number; gt_ids?: number[] | null;
      decision?: {track_ids?: number[]; reviewed_frames?: number[]};
      anchor_proposals?: {track_ids: number[]}[] } }>(
    `/api/development-evaluation?version=${encodeURIComponent(evaluation ?? '')}&run=${encodeURIComponent(version)}&method=${encodeURIComponent(replayMethod)}`,
    0, Boolean(evaluation && version),
  )
  const replayData = replay.data?.version === evaluation ? replay.data : null
  const replayCase = replayData?.cases?.find(item => item.frame === initialFrame)
  const truth = replayData?.truth
  const review = replayData?.pair_review
  const setRun = (next: string) => setQuery({ run: next }, { replace: true })
  const detail = useApi<Run>(version ? endpoint + '/' + version : '', 2, Boolean(version))
  const run = detail.data?.version === version ? detail.data : null
  const report = run?.result
  const media = endpoint + '/' + version + '/'
  const working = Boolean(run && ['starting', 'loading', 'inference', 'evidence', 'preview'].includes(run.stage))
  const compatible = diagnostics.data?.protocol === requiredProtocol

  async function start(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    setSubmitError('')
    setSending(true)
    try {
      const response = await fetch(endpoint, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ video_id: video, fusion, method }),
      })
      const payload = await response.json()
      if (!response.ok) throw new Error(typeof payload.detail === 'string' ? payload.detail : 'Yêu cầu phân tích thất bại.')
      setRun(payload.version)
      runs.refresh()
    } catch (cause) {
      setSubmitError(cause instanceof Error ? cause.message : 'Không kết nối được dashboard.')
    } finally {
      setSending(false)
    }
  }

  return <section className="analysis-page">
    <h1>Phân tích video</h1>
    <p>Chạy B0/B1 và B2 trên cùng MP4 để tìm thời điểm nghi va chạm và xem bằng chứng.</p>
    <form className="panel analysis-controls" onSubmit={start}>
      <label>Video MP4<select value={video} onChange={event => setVideo(event.target.value)}>
        {!video && <option value="">Chưa có video</option>}
        {videos.data?.videos.map(item => <option value={item} key={item}>{item}</option>)}
      </select></label>
      <label>Kết hợp tín hiệu<select value={fusion} onChange={event => setFusion(event.target.value)}>
        <option value="or">OR · Một trong hai nhánh</option>
        <option value="and">AND · Cả hai cùng khung hình</option>
        <option value="b1-only">Chỉ dùng B1</option>
      </select></label>
      <label>Bộ lọc B1<select value={method} onChange={event => setMethod(event.target.value)}>
        <option value="3-of-5">3 trên 5 khung hình</option><option value="ema">EMA</option>
      </select></label>
      <button className="button primary" disabled={!video || sending || working}>{sending ? 'Đang gửi…' : 'Chạy phân tích'}</button>
      <p className="analysis-note">Để chọn MP4 khác, đặt file vào <code>data_samples/mvp/</code> rồi <button className="text-button" type="button" onClick={videos.refresh}>nạp lại danh sách</button>.</p>
    </form>
    {(submitError || videos.error || runs.error || detail.error) &&
      <p role="alert">{submitError || videos.error || runs.error || detail.error}</p>}
    {version && <div className="panel analysis-status">
      <label>Lượt phân tích<select value={version} onChange={event => setRun(event.target.value)}>
        {!runs.data?.runs.some(item => item.version === version) && <option value={version}>{version}</option>}
        {runs.data?.runs.map(item => <option value={item.version} key={item.version}>{item.version} · {item.source}</option>)}
      </select></label>
      <div role="status">
        <strong>{run ? stages[run.stage] : 'Đang đọc tiến độ'}</strong>
        {run?.stage === 'inference' && <><progress value={run.frames_done} max={run.frames_total || 1}/>
          <span>{run.frames_done} / {run.frames_total} khung hình</span></>}
        {run?.stage === 'evidence' && <p>{run.evidence_done} / {run.evidence_total} bộ bằng chứng</p>}
        {run?.error && <p>{run.error}</p>}
      </div>
    </div>}
    {!compatible && <div className="panel">
      {diagnostics.loading ? <p role="status">Đang kiểm phiên bản backend…</p> : <>
        <p role="alert">Backend trên cổng {location.port} chưa tương thích với trang Phân tích. Khởi động lại dashboard trên cổng này rồi thử lại.</p>
        <button className="button secondary" onClick={diagnostics.refresh}>Kiểm lại máy chủ</button>
      </>}
    </div>}
    {replay.error && evaluation && <p role="alert">{replay.error}</p>}
    {truth && <p>Ground truth · {truth.label === 'negative' ? 'Âm toàn clip' : truth.label === 'interval'
      ? `Khoảng va chạm frame ${truth.onset}–${truth.end}` : `Mốc tác động frame ${truth.onset}`}.
      {replayCase && <span> {replayMethod} · frame {initialFrame} · {
        reviewClasses[replayCase.classification] ?? 'chưa thể chấm'}.</span>}</p>}
    {review && <p data-pair-status={review.status}>Rà cặp B2 · {
      review.status === 'verified' ? 'Đã xác minh' : review.status === 'rejected' ? 'Đề xuất đã loại' : 'Chưa xác minh'}
      {review.gt_ids?.length ? ` · GT ID ${review.gt_ids.join(' / ')}` : ''}
      {review.decision?.track_ids && review.status === 'verified'
        ? ` · track ${review.decision.track_ids.join(' / ')} · frame ${review.decision.reviewed_frames?.join('–')}`
        : review.anchor_proposals?.length ? ` · gợi ý tại frame ${review.onset}: ${review.anchor_proposals[0].track_ids.join(' / ')}` : ''}.
    </p>}
    {compatible && report && <AnalysisPlayback key={version + initialFrame} url={media.slice(0, -1)} report={report}
      initialFrame={initialFrame} associations={replayData?.spatial_frames} regionFrames={replayData?.region_frames}/>}
  </section>
}
