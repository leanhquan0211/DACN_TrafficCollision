"""Materialize 57 unexposed, non-v009 UA-DETRAC train sequences from DETRAC-Images.zip into 25fps H.264 MP4s."""
from __future__ import annotations

import csv
import json
import subprocess
import tempfile
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

ROOT = Path(r"N:\OneDrive\UIT\HK1\ĐACN\DACN_TrafficCollision")
ZIP_PATH = ROOT / "data_raw/ua_detrac/DETRAC-Images.zip"
XML_ZIP = ROOT / "data_raw/ua_detrac/annotations/DETRAC-Train-Annotations-XML.zip"
V009_CSV = ROOT / "outputs/data_audits/v009_cohort_qualification/detrac_camera_screen.csv"
OUT_MP4_DIR = ROOT / "data_raw/ua_detrac/mp4_25fps"
REPORT_PATH = ROOT / "outputs/data_audits/v032_final_eval_scope_lock/detrac_57_materialization_report.json"


def _probe_mp4(mp4: Path) -> dict:
    out = subprocess.check_output(
        [
            "ffprobe", "-v", "error", "-select_streams", "v:0",
            "-show_entries", "stream=codec_name,pix_fmt,width,height,r_frame_rate,nb_frames:format=duration",
            "-of", "json", str(mp4),
        ],
        text=True,
    )
    d = json.loads(out)
    st = d["streams"][0]
    return {
        "codec": st.get("codec_name"),
        "pix_fmt": st.get("pix_fmt"),
        "width": int(st.get("width") or 0),
        "height": int(st.get("height") or 0),
        "r_fps": st.get("r_frame_rate"),
        "nb_frames": int(st.get("nb_frames") or 0),
        "duration_s": round(float(d.get("format", {}).get("duration") or 0.0), 3),
        "size_bytes": mp4.stat().st_size,
    }


def main() -> int:
    OUT_MP4_DIR.mkdir(parents=True, exist_ok=True)
    with V009_CSV.open(encoding="utf-8-sig") as f:
        v009_mvi = {x["video"] for x in csv.DictReader(f)}
    excluded = {"MVI_20011", "MVI_20012", "MVI_20032"} | v009_mvi

    targets = []
    with zipfile.ZipFile(XML_ZIP) as zxml:
        for m in sorted(zxml.namelist()):
            if not m.endswith(".xml"):
                continue
            seq = Path(m).stem
            if seq in excluded:
                continue
            root = ET.fromstring(zxml.read(m))
            attrs = root.find("sequence_attribute").attrib if root.find("sequence_attribute") is not None else {}
            frames = root.findall("frame")
            targets.append({
                "seq": seq,
                "xml_frames": len(frames),
                "weather": attrs.get("sence_weather", ""),
                "camera_state": attrs.get("camera_state", ""),
                "boxes": sum(len(fr.findall(".//box")) for fr in frames),
            })

    results = []
    errors = []
    with zipfile.ZipFile(ZIP_PATH) as zimg:
        by_seq: dict[str, list[str]] = {}
        for name in zimg.namelist():
            if not name.lower().endswith(".jpg"):
                continue
            for part in name.split("/"):
                if part.startswith("MVI_"):
                    by_seq.setdefault(part, []).append(name)
                    break

        for t in targets:
            seq = t["seq"]
            mp4 = OUT_MP4_DIR / f"{seq}.mp4"
            members = sorted(by_seq.get(seq, []))
            if not members:
                errors.append({"seq": seq, "reason": "no_jpgs_in_zip"})
                continue

            need_build = True
            if mp4.is_file() and mp4.stat().st_size > 1024:
                try:
                    info = _probe_mp4(mp4)
                    if info["nb_frames"] == len(members) and info["r_fps"] == "25/1":
                        need_build = False
                except Exception:
                    need_build = True

            if need_build:
                with tempfile.TemporaryDirectory() as td:
                    tdp = Path(td)
                    for idx, mem in enumerate(members, start=1):
                        (tdp / f"img{idx:05d}.jpg").write_bytes(zimg.read(mem))
                    tmp_mp4 = OUT_MP4_DIR / f"{seq}.tmp.mp4"
                    cmd = [
                        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                        "-framerate", "25",
                        "-i", str(tdp / "img%05d.jpg"),
                        "-c:v", "libx264", "-preset", "veryfast", "-crf", "18",
                        "-pix_fmt", "yuv420p", "-movflags", "+faststart",
                        str(tmp_mp4),
                    ]
                    subprocess.run(cmd, check=True)
                    tmp_mp4.replace(mp4)

            info = _probe_mp4(mp4)
            ok = info["nb_frames"] == len(members) and info["r_fps"] == "25/1"
            if not ok:
                errors.append({"seq": seq, "reason": "frame_or_fps_mismatch", "info": info, "xml_frames": t["xml_frames"]})
            results.append({**t, "mp4_rel_path": mp4.relative_to(ROOT).as_posix(), "verified_ok": ok, **info})
            print(f"{seq}: {info['nb_frames']}f ({info['duration_s']}s) {t['weather']}/{t['camera_state']} ok={ok}")

    report = {
        "total_targets": len(targets),
        "verified_ok_count": sum(1 for r in results if r["verified_ok"]),
        "total_duration_s": round(sum(r["duration_s"] for r in results), 2),
        "errors": errors,
        "sequences": results,
    }
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("DETRAC_57_SUMMARY:", json.dumps({"total": len(results), "verified_ok": report["verified_ok_count"], "total_duration_s": report["total_duration_s"], "errors": len(errors)}))
    return 0 if not errors else 1


if __name__ == "__main__":
    raise SystemExit(main())
