"""Tái xác nhận một đợt đang mở khi có bằng chứng causal mới từ nhánh hoặc cặp."""
from bisect import bisect_left, bisect_right


def renew_scene_edges(rows, active, episodes, points, quiet):
    """Giữ cạnh mở gốc, tách đợt khi cạnh xác nhận thật cách mốc trước đủ lâu."""
    points = sorted(set(points))
    result = []
    active_frames = [i for i, on in enumerate(active) if on]
    for episode in episodes:
        first, last = episode['frame_index'], episode['last_signal_frame']
        edges = [first]
        for frame in points[bisect_right(points, first):bisect_right(points, last)]:
            if active[frame] and frame-edges[-1] >= quiet:
                edges.append(frame)
        # Dừng đoạn trước ở frame thực sự bật gần nhất trước lần tái xác nhận.
        for frame, next_edge in zip(edges, [*edges[1:], last+1], strict=True):
            final = active_frames[bisect_left(active_frames, next_edge)-1]
            result.append(dict(frame_index=frame, last_signal_frame=final,
                               timestamp_s=rows[frame]['timestamp_s'],
                               renewed=frame!=first, original_scene_frame=first))
    return result
