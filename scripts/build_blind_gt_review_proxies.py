"""Generate browser-compatible H.264/yuv420p/faststart review proxies for non-H.264 queue videos.

Preserves original raw videos untouched, keeps exact FPS, frame count, and PTS 1:1 mapping.
"""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
QUEUE_PATH = ROOT / "outputs/data_audits/v028_global_inventory_and_cohorts/blind_gt_unified_queue_54.json"
PROXY_DIR = ROOT / "outputs/data_audits/v028_global_inventory_and_cohorts/review_proxies"
MANIFEST_PATH = ROOT / "outputs/data_audits/v028_global_inventory_and_cohorts/review_proxy_manifest.json"


def _probe_stream(path: Path) -> dict:
    out = subprocess.check_output(
        [
            "ffprobe", "-v", "error",
            "-show_entries", "stream=codec_name,codec_tag_string,pix_fmt,width,height,r_frame_rate,avg_frame_rate,nb_frames,duration:format=duration,size",
            "-of", "json", str(path),
        ],
        text=True,
    )
    d = json.loads(out)
    st = d["streams"][0]
    return {
        "codec_name": st.get("codec_name"),
        "codec_tag_string": st.get("codec_tag_string"),
        "pix_fmt": st.get("pix_fmt"),
        "width": int(st.get("width") or 0),
        "height": int(st.get("height") or 0),
        "r_frame_rate": st.get("r_frame_rate"),
        "avg_frame_rate": st.get("avg_frame_rate"),
        "nb_frames": int(st.get("nb_frames") or 0),
        "duration_s": float(d.get("format", {}).get("duration") or st.get("duration") or 0.0),
        "size_bytes": path.stat().st_size,
    }


def _first_last_pts(path: Path) -> tuple[float, float]:
    out = subprocess.check_output(
        [
            "ffprobe", "-v", "error", "-select_streams", "v:0",
            "-show_entries", "packet=pts_time", "-of", "csv=p=0", str(path),
        ],
        text=True,
    )
    pts = [float(x) for x in out.splitlines() if x.strip() and x.strip() != "N/A"]
    return (min(pts), max(pts)) if pts else (0.0, 0.0)


def main() -> int:
    q = json.loads(QUEUE_PATH.read_text(encoding="utf-8"))
    PROXY_DIR.mkdir(parents=True, exist_ok=True)
    records = []
    errors = []

    for it in q["items"]:
        sid = it["source_id"]
        orig_rel = it["mp4_rel_path"]
        orig_path = ROOT / orig_rel
        orig_info = _probe_stream(orig_path)
        if orig_info["codec_name"] == "h264" and orig_info["pix_fmt"] == "yuv420p":
            continue

        proxy_path = PROXY_DIR / f"{sid}.mp4"
        proxy_rel = proxy_path.relative_to(ROOT).as_posix()
        need_build = True
        if proxy_path.is_file() and proxy_path.stat().st_size > 1024:
            try:
                pi = _probe_stream(proxy_path)
                if pi["codec_name"] == "h264" and pi["nb_frames"] == orig_info["nb_frames"]:
                    need_build = False
            except Exception:
                need_build = True

        if need_build:
            tmp_proxy = PROXY_DIR / f"{sid}.tmp.mp4"
            cmd = [
                "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                "-i", str(orig_path),
                "-c:v", "libx264", "-preset", "fast", "-crf", "23",
                "-pix_fmt", "yuv420p", "-g", "25", "-keyint_min", "25",
                "-fps_mode", "passthrough", "-an", "-movflags", "+faststart",
                str(tmp_proxy),
            ]
            subprocess.run(cmd, check=True)
            tmp_proxy.replace(proxy_path)

        proxy_info = _probe_stream(proxy_path)
        op0, op1 = _first_last_pts(orig_path)
        pp0, pp1 = _first_last_pts(proxy_path)
        mapping_ok = (
            proxy_info["codec_name"] == "h264"
            and proxy_info["pix_fmt"] == "yuv420p"
            and proxy_info["nb_frames"] == orig_info["nb_frames"]
            and proxy_info["width"] == orig_info["width"]
            and proxy_info["height"] == orig_info["height"]
            and proxy_info["r_frame_rate"] == orig_info["r_frame_rate"]
            and abs(proxy_info["duration_s"] - orig_info["duration_s"]) <= 0.01
            and abs(pp0 - op0) <= 0.005
            and abs(pp1 - op1) <= 0.005
        )
        rec = {
            "source_id": sid,
            "original_rel_path": orig_rel,
            "proxy_rel_path": proxy_rel,
            "original": orig_info,
            "proxy": proxy_info,
            "orig_pts_range": [round(op0, 4), round(op1, 4)],
            "proxy_pts_range": [round(pp0, 4), round(pp1, 4)],
            "mapping_verified": mapping_ok,
        }
        records.append(rec)
        if not mapping_ok:
            errors.append(sid)
        print(f"{sid}: orig={orig_info['codec_name']}/{orig_info['nb_frames']}f -> proxy={proxy_info['codec_name']}/{proxy_info['nb_frames']}f mapping_ok={mapping_ok}")

    summary = {
        "total_proxies": len(records),
        "mapping_verified_count": sum(1 for r in records if r["mapping_verified"]),
        "errors": errors,
        "proxies": records,
    }
    MANIFEST_PATH.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print("SUMMARY:", json.dumps({"total_proxies": summary["total_proxies"], "mapping_verified_count": summary["mapping_verified_count"], "errors": errors}))
    return 0 if not errors else 1


if __name__ == "__main__":
    raise SystemExit(main())
