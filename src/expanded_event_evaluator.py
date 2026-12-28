"""Chấm mốc cảnh báo development trên PTS đã đối chiếu với nhãn."""
from collections import Counter
from statistics import mean, median

REFERENCE_ROLES = frozenset({'development_consumed', 'consumed_holdout_posthoc_diagnostic'})


def score_episode_window(spec, pts, active, episodes, policy):
    """Dùng edge FSM cho detection và trạng thái thô tại mốc cho early warning."""
    negative = spec['label'] == 'negative'
    historic = spec.get('role') == 'development_consumed'
    if not negative:
        onset = spec['onset']
        first = pts[onset]
        end = (first + policy['impact_detection_post_s'] if spec['label'] == 'point'
               else pts[spec['end']] + policy['interval_post_grace_s'])
        covered = not historic and pts[-1] + 1e-8 >= end
        label = dict(frame=onset, timestamp_s=first, event_id=spec['event_id'])

    matches, missed, censored, alerts = [], [], [], []
    for episode in episodes:
        frame = episode['frame_index']
        at = pts[frame]
        alert = dict(frame=frame, timestamp_s=at, last_frame=episode['last_signal_frame'])
        if episode.get('renewed'):
            alert.update(renewed=True, original_scene_frame=episode['original_scene_frame'])
        if negative:
            key = 'fp'
        elif not covered:
            key = 'unknown'
            alert['classification_detail'] = 'positive_window_not_scored'
        elif first <= at <= end + 1e-8:
            key = 'duplicate' if matches else 'tp'
            if key == 'tp':
                matches.append(dict(**label, alert_frame=frame, delay_frames=frame-onset,
                                    delay_seconds=at-first))
        elif first-policy['early_window_s']-1e-8 <= at < first and active[onset] and alert['last_frame'] >= onset:
            key = 'early'
            alert.update(early_lead_frames=onset-frame, early_lead_seconds=first-at)
        elif at < first and active[onset] and alert['last_frame'] >= onset:
            key = 'preexisting'
        else:
            key = 'unknown'
            alert['classification_detail'] = 'outside_window_after' if at > end else 'outside_window_before'
        alerts.append(dict(**alert, classification=key))
    if not negative:
        if not covered:
            censored.append(dict(**label, reason='historical_author_test' if historic else 'truncated_detection_window'))
        elif not matches:
            missed.append(dict(label))
    return dict(alerts=alerts, matches=matches, missed=missed, censored=censored,
                active_frames=sum(active))


def aggregate(videos, method):
    """Tách mẫu số dương được chấm và thời lượng toàn clip âm trên PTS phát."""
    negative = [video for video in videos if video['label'] == 'negative']
    timed = sum(video['duration_seconds'] for video in negative)
    verified = [video for video in negative if video.get('verified_fps')]
    verified_seconds = sum(video['duration_seconds'] for video in verified)
    results = [video['methods'][method] for video in videos]
    counts = Counter(alert['classification'] for r in results for alert in r['alerts'])
    tp, fn, duplicate = counts['tp'], sum(len(r['missed']) for r in results), counts['duplicate']
    fp = counts['fp']
    delay = [item for r in results for item in r['matches']]
    early = [item['early_lead_seconds'] for r in results for item in r['alerts']
             if item['classification'] == 'early']
    verified_fp = sum(a['classification'] == 'fp' for video in verified
                      for a in video['methods'][method]['alerts'])
    return dict(videos=len(videos), negative_videos=len(negative), evaluable_events=tp+fn,
                tp=tp, fn=fn, fp=fp+duplicate, false_alerts=fp, timed_false_alerts=fp,
                censored=sum(len(r['censored']) for r in results), duplicates=duplicate,
                recall=tp/(tp+fn) if tp+fn else None,
                precision=tp/(tp+fp+duplicate) if negative and tp+fn and tp+fp+duplicate else None,
                f1=2*tp/(2*tp+fn+fp+duplicate) if negative and tp+fn else None,
                labeled_negative_seconds=timed, false_alerts_per_hour=fp*3600/timed if timed else None,
                verified_negative_seconds=verified_seconds,
                verified_negative_false_alerts=verified_fp,
                verified_negative_fp_per_hour=verified_fp*3600/verified_seconds if verified_seconds else None,
                early_alerts=len(early), median_early_lead_seconds=median(early) if early else None,
                preexisting_alerts=counts['preexisting'], unknown_alerts=counts['unknown'],
                mean_delay_frames=mean(r['delay_frames'] for r in delay) if delay else None,
                mean_delay_seconds=mean(r['delay_seconds'] for r in delay) if delay else None,
                median_delay_seconds=median(r['delay_seconds'] for r in delay) if delay else None,
                duration_seconds=sum(video['duration_seconds'] for video in videos), point_probes=[])
