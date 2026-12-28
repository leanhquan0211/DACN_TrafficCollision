"""Chạy dashboard local đọc kết quả và phân tích MP4 offline.

Cài requirements-dashboard.txt trong .venv-dashboard rồi chạy file này.
API phục vụ media theo danh mục mẫu hoặc theo lượt phân tích canonical.
"""
from __future__ import annotations

import argparse
import json
import os
import re
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from fastapi import FastAPI, HTTPException, Query, Request, Response
from fastapi.responses import FileResponse
from pydantic import BaseModel
from typing import Literal
from urllib.parse import urlsplit
from src.dashboard_analysis import AnalysisJobs
from src.dashboard_data import DashboardStore
from src.storage_paths import VERSION, inside, storage_root

ANALYSIS_API = 3


class AnalysisInput(BaseModel):
    video_id: str
    fusion: Literal['or', 'and', 'b1-only'] = 'or'
    method: Literal['3-of-5', 'ema'] = '3-of-5'


def create_app(root: Path = ROOT):
    """Factory cho test bằng fixture tạm, không cần dataset hoặc GPU."""
    store = DashboardStore(root)
    app = FastAPI(title="Traffic Observatory", docs_url="/api/docs", redoc_url=None)
    app.state.store = store
    analysis = AnalysisJobs(root)

    def checked(fn, *args):
        try:
            return fn(*args)
        except ValueError as exc:
            raise HTTPException(404, str(exc)) from exc
        except (OSError, KeyError) as exc:
            raise HTTPException(422, "Artifact thiếu hoặc không đọc được; xem dữ liệu nguồn.") from exc

    @app.get("/api/health")
    def health():
        return {"status": "ok", "mode": "read_only", "training_controls": False,
                "local_video_analysis": True}

    @app.get("/api/analysis/diagnostics")
    def analysis_diagnostics(response: Response, run: str | None = None):
        response.headers["Cache-Control"] = "no-store"
        index = root/"frontend/dist/index.html"
        bundle = re.search(r'src="([^"]*assets/[^"]+\.js)"',
                           index.read_text(encoding="utf-8")) if index.is_file() else None
        info = {"protocol": ANALYSIS_API, "pid": os.getpid(), "working_directory": str(Path.cwd()),
                "project_root": str(root.resolve()), "backend": __file__, "argv": sys.argv,
                "bundle": bundle[1] if bundle else None,
                "capabilities": ["source-range", "timeline", "prediction-chunks", "development-report"]}
        if run:
            result = checked(analysis.completed, run)
            path = analysis.folder(run)
            source = analysis.source(result)
            info["artifact"] = {"version": run, "source_available": source is not None,
                                "source_bytes": source.stat().st_size if source else None,
                                "prediction_cache": (path/"signals.jsonl").is_file(),
                                "frames": result["frames"]}
            if source:
                info["artifact"]["served_media"] = checked(analysis.input_video, run).name
        return info

    @app.get("/api/analysis/videos")
    def analysis_videos():
        return {"videos": list(analysis.videos())}

    @app.get("/api/analysis/runs")
    def analysis_runs():
        return {"runs": analysis.list_runs()}

    @app.post("/api/analysis/runs", status_code=202)
    def analysis_start(value: AnalysisInput, request: Request):
        origin = urlsplit(request.headers.get('origin', ''))
        if (request.url.hostname not in {'127.0.0.1', 'localhost'} or
                (origin.netloc and (origin.hostname not in {'127.0.0.1', 'localhost'} or
                                    origin.scheme not in {'http', 'https'})) or
                request.headers.get('sec-fetch-site') == 'cross-site' or
                request.headers.get('origin') == 'null'):
            raise HTTPException(403, 'Phân tích chỉ nhận yêu cầu từ giao diện local.')
        try:
            return {"version": analysis.start(value.video_id, value.fusion, value.method)}
        except BlockingIOError as exc:
            raise HTTPException(409, str(exc)) from exc
        except (OSError, ValueError) as exc:
            raise HTTPException(422, str(exc)) from exc

    @app.get("/api/analysis/runs/{version}")
    def analysis_status(version: str):
        return checked(analysis.status, version)

    @app.get("/api/analysis/runs/{version}/timeline")
    def analysis_timeline(version: str):
        return checked(analysis.timeline, version)

    @app.get("/api/analysis/runs/{version}/predictions")
    def analysis_predictions(version: str, chunk: int = Query(0, ge=0)):
        return checked(analysis.predictions, version, chunk)

    @app.get("/api/analysis/runs/{version}/source")
    def analysis_source(version: str):
        return FileResponse(checked(analysis.input_video, version), media_type="video/mp4")

    @app.get("/api/analysis/runs/{version}/evidence/{name}")
    def analysis_evidence(version: str, name: str):
        return FileResponse(checked(analysis.media, version, name), content_disposition_type="inline")

    @app.get("/api/development-evaluation")
    def development_evaluation(version: str | None = None, run: str | None = None, method: str | None = None):
        base = storage_root(root, 'shared_evaluation')
        folders = [p for p in base.glob('v*_development_batch') if VERSION.fullmatch(p.name)
                   and (p/'development_report.json').is_file()]
        if version is not None:
            folders = [p for p in folders if p.name == version]
            if not folders:
                raise HTTPException(404, "Không tìm thấy phiên bản đánh giá.")
        if not folders:
            return {"version": None, "report": None}
        folder = max(folders)
        path = inside(root, folder/'development_report.json')
        report = checked(lambda: json.loads(path.read_text(encoding='utf-8')))
        if run is not None:
            video = next((v for v in report['videos'] if v['run']==run), None)
            if video is None:
                raise HTTPException(404, "Video không thuộc phiên bản đánh giá.")
            result = video.get('methods', {}).get(method, {})
            reviews = [p for p in storage_root(root,'data_audit').glob('v*_b2_pair_readiness')
                       if VERSION.fullmatch(p.name) and (p/'pair_review.json').is_file()]
            pair_review = None
            if reviews:
                review_doc = checked(lambda: json.loads(inside(root,max(reviews)/'pair_review.json').read_text(encoding='utf-8')))
                pair_review = next((v for v in review_doc['videos'] if v.get('run')==run),None)
            return {"version": folder.name, "spatial_frames": video.get('spatial_frames', {}),
                    "region_frames": video.get('region_frames',{}), "pair_review": pair_review,
                    "truth": {key:video.get(key) for key in ('label','onset','end')},
                    "cases": [{**item, 'classification':'fn'} for item in result.get('missed', [])]
                    + result.get('alerts', [])}
        return {"version": folder.name, "report": report}

    @app.get("/api/development-evaluation/{version}/false-alert-details")
    def development_false_alert_details(version: str):
        if not VERSION.fullmatch(version) or not version.endswith('_development_batch'):
            raise HTTPException(404, 'Phiên bản báo cáo không hợp lệ.')
        folder = storage_root(root, 'shared_evaluation')/version
        path = inside(root, folder/'false_alert_details.json')
        if not path.is_file() or not (folder/'development_report.json').is_file():
            raise HTTPException(404, 'Lượt này chưa có chi tiết báo sai.')
        return FileResponse(path, media_type='application/json', filename=version+'_false_alert_details.json')

    @app.get("/api/runs")
    def runs():
        return store.runs()

    @app.get("/api/runs/{run_id}")
    def run(run_id: str):
        return checked(store.run, run_id)

    @app.get("/api/runs/{run_id}/dataset")
    def dataset(run_id: str, split: str = Query("all", pattern="^(all|train|val|test|reserve)$")):
        return checked(store.dataset, run_id, split)

    @app.get("/api/kaggle")
    def kaggle(version: int = Query(12, ge=1, le=10000)):
        return store.cloud(version)

    @app.get("/api/runs/{run_id}/cases")
    def cases(run_id: str, kind: str = Query("all", pattern="^(all|tp|fp|fn)$"),
              search: str = Query("", max_length=100), offset: int = Query(0, ge=0), limit: int = Query(24, ge=1, le=100)):
        return checked(store.cases, run_id, kind, search, offset, limit)

    @app.get("/api/temporal")
    def temporal():
        return store.temporal()

    @app.get("/api/documents")
    def documents():
        return store.documents()

    @app.get("/api/project")
    def project():
        return store.project()

    @app.get("/api/explore")
    def explore():
        return checked(store.explore)

    @app.get("/api/artifacts")
    def artifacts():
        return checked(store.artifacts)

    @app.get("/api/media/{key}")
    def media(key: str):
        path = store.media_path(key)
        if path is None:
            raise HTTPException(404, "Media không có trong danh mục; tải lại trang nguồn.")
        # FileResponse hỗ trợ byte range để video có thể tua mà không tải cả file.
        return FileResponse(path, content_disposition_type="inline")

    @app.get("/{path:path}", include_in_schema=False)
    def frontend(path: str):
        if path == "api" or path.startswith("api/"):
            raise HTTPException(404, "Không có API này")
        dist = (root / "frontend/dist").resolve()
        target = (dist / path).resolve()
        if not target.is_relative_to(dist):
            raise HTTPException(404)
        if target.is_file():
            return FileResponse(target)
        if (dist / "index.html").is_file():
            return FileResponse(dist / "index.html", headers={"Cache-Control": "no-cache"})
        raise HTTPException(404, "Chưa build frontend. Chạy npm run build trong frontend hoặc dùng Vite dev.")

    return app


def main():
    parser = argparse.ArgumentParser(description="Local artifact dashboard and offline MP4 inference")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    import uvicorn
    uvicorn.run(create_app(), host="127.0.0.1", port=args.port, access_log=False)


if __name__ == "__main__":
    main()
