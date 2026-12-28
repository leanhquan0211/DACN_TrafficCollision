"""Persistent, single-instance, atomic-status Kaggle GPU batch orchestrator for v033."""
from __future__ import annotations

import json
import msvcrt
import os
import shutil
import subprocess
import sys
import time
import traceback
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.kaggle_manager import _decode_subprocess_bytes, _run_kaggle  # noqa: E402
from scripts.prepare_and_run_v033_kaggle import KAGGLE_USER, make_kernel_dir  # noqa: E402

V033_DIR = ROOT / "outputs/final_evaluation/v033_locked_final_results"
OUT_ROOT = V033_DIR / "kaggle_outputs"
LOCAL_RUNTIME = Path(os.environ.get("LOCALAPPDATA", str(Path.home() / "AppData/Local"))) / "DACN_v033_orchestrator"
STAGING_ROOT = LOCAL_RUNTIME / "staging"
STATUS_JSON = V033_DIR / "execution_status.json"
LEDGER_JSON = V033_DIR / "kaggle_job_ledger.json"
LOCAL_STATUS_JSON = LOCAL_RUNTIME / "execution_status.json"
LOCAL_LEDGER_JSON = LOCAL_RUNTIME / "kaggle_job_ledger.json"
PID_FILE = LOCAL_RUNTIME / "orchestrator_pid.txt"
LOCK_FILE = LOCAL_RUNTIME / "orchestrator.lock"
HB_FILE = LOCAL_RUNTIME / "orchestrator_heartbeat.txt"
REPO_HB_FILE = V033_DIR / "orchestrator_heartbeat.txt"
LOG_FILE = LOCAL_RUNTIME / "orchestrator.log"
REPO_LOG_FILE = V033_DIR / "orchestrator.log"
DONE_MARKER = V033_DIR / "COMPLETION_MARKER.txt"
BLOCKER_FILE = V033_DIR / "BLOCKER_REPORT.json"

EXPECTED_COUNTS: dict[int, int] = {1: 139, 2: 24, 3: 18, 4: 182, 5: 21, 6: 24}
TOTAL_EXPECTED_VIDEOS = 408
CONFIGS_9: tuple[str, ...] = (
    "B0",
    "B1",
    "B2",
    "E3_T0_last",
    "E3_T0_agg",
    "E3_B3_GRU",
    "E3_B3_TimeAware",
    "Secondary_F3_OOF_T0_last_thr0.70",
    "Primary_F0_AND_B3_GRU_thr0.60",
)
MAX_DOWNLOAD_RETRIES = 6
MAX_GPU_SLOT_RETRIES = 20
MAX_PUSH_RETRIES = 3

ACTIVE_STATES = frozenset({
    "PENDING",
    "WAITING_FOR_GPU_SLOT",
    "GPU_RUNNING",
    "KAGGLE_COMPLETE",
    "DOWNLOAD_PENDING",
    "DOWNLOAD_RETRY",
})


def log(msg: str) -> None:
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    LOCAL_RUNTIME.mkdir(parents=True, exist_ok=True)
    with LOG_FILE.open("a", encoding="utf-8") as f:
        f.write(line + "\n")
    try:
        with REPO_LOG_FILE.open("a", encoding="utf-8") as f:
            f.write(line + "\n")
    except OSError:
        pass
    print(line, flush=True)


def atomic_write_json(path: Path, payload: dict, *, non_fatal: bool = False) -> bool:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    text = json.dumps(payload, indent=2, ensure_ascii=False)
    for attempt in range(5):
        try:
            tmp.write_text(text, encoding="utf-8")
            os.replace(tmp, path)
            return True
        except OSError as exc:
            if attempt < 4:
                time.sleep(0.2 * (2 ** attempt))
                continue
            if non_fatal:
                print(f"[WARN] Non-fatal write failure for {path.name}: {exc}", flush=True)
                return False
            raise
    return False


def k_status(kid: str) -> str:
    p = _run_kaggle(["kernels", "status", kid], check=False)
    txt = f"{p.stdout or ''}\n{p.stderr or ''}".lower()
    if "complete" in txt:
        return "complete"
    if "error" in txt or "cancel" in txt:
        return "error"
    if "running" in txt or "queued" in txt:
        return "running"
    return "not_submitted"


def k_push(idx: int) -> tuple[bool, str]:
    kdir = make_kernel_dir(idx, f"{KAGGLE_USER}/dacn-v033-media-b{idx}")
    p = _run_kaggle(["kernels", "push", "-p", str(kdir)], check=False)
    out = (p.stdout or p.stderr or "").strip()
    ok = p.returncode == 0 and "error" not in out.lower()
    return ok, out


def _find_prediction_jsonl(idx: int, search_dir: Path) -> Path | None:
    """Locate predictions_b{idx}.jsonl (or nested/zipped equivalent) without lossy decoding."""
    if not search_dir.exists():
        return None
    direct = search_dir / f"predictions_b{idx}.jsonl"
    if direct.is_file() and direct.stat().st_size > 0:
        return direct
    for cand in sorted(search_dir.rglob(f"predictions_b{idx}.jsonl")):
        if cand.is_file() and cand.stat().st_size > 0:
            return cand
    for cand in sorted(search_dir.rglob("all_9_configs_predictions.jsonl")):
        if cand.is_file() and cand.stat().st_size > 0:
            return cand
    for zpath in sorted(search_dir.rglob("*.zip")):
        try:
            with zipfile.ZipFile(zpath, "r") as zf:
                for name in zf.namelist():
                    if name.endswith(f"predictions_b{idx}.jsonl") or name.endswith("all_9_configs_predictions.jsonl"):
                        target = search_dir / f"predictions_b{idx}.jsonl"
                        with zf.open(name, "r") as src, target.open("wb") as dst:
                            shutil.copyfileobj(src, dst)
                        if target.is_file() and target.stat().st_size > 0:
                            return target
        except Exception:
            continue
    return None


def verify_batch_output(idx: int, out_dir: Path) -> tuple[bool, str, set[str]]:
    """Strictly validate UTF-8 JSONL, unique video_ids, expected count, and all 9 configs."""
    pred_file = _find_prediction_jsonl(idx, out_dir)
    if pred_file is None:
        return False, "missing_predictions_jsonl", set()

    # Promote nested/fallback file to canonical out_dir/predictions_b{idx}.jsonl if needed
    canonical = out_dir / f"predictions_b{idx}.jsonl"
    if pred_file.resolve() != canonical.resolve():
        out_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(pred_file, canonical)
        pred_file = canonical

    try:
        raw_text = pred_file.read_text(encoding="utf-8")
    except UnicodeDecodeError as exc:
        return False, f"utf8_decode_error:{exc}", set()

    lines = [ln for ln in raw_text.splitlines() if ln.strip()]
    if not lines:
        return False, "empty_jsonl", set()

    video_ids: set[str] = set()
    dup_ids: list[str] = []
    for line_no, ln in enumerate(lines, start=1):
        try:
            obj = json.loads(ln)
        except json.JSONDecodeError as exc:
            return False, f"invalid_json_line_{line_no}:{exc}", set()
        if not isinstance(obj, dict):
            return False, f"non_object_line_{line_no}", set()
        if obj.get("error"):
            return False, f"processing_error_line_{line_no}:{obj.get('error')}", set()
        vid = obj.get("video_id")
        if not vid or not isinstance(vid, str):
            return False, f"missing_video_id_line_{line_no}", set()
        if vid in video_ids:
            dup_ids.append(vid)
        video_ids.add(vid)
        cfgs = obj.get("configs")
        if not isinstance(cfgs, dict):
            return False, f"missing_configs_line_{line_no}:{vid}", set()
        missing_cfgs = [c for c in CONFIGS_9 if c not in cfgs]
        if missing_cfgs:
            return False, f"missing_locked_configs_line_{line_no}:{vid}:{missing_cfgs}", set()

    if dup_ids:
        return False, f"duplicate_video_ids:{dup_ids[:5]}", video_ids
    expected = EXPECTED_COUNTS[idx]
    if len(video_ids) != expected:
        return False, f"video_count_mismatch:got={len(video_ids)}_expected={expected}", video_ids
    return True, f"valid_videos={len(video_ids)}", video_ids


def k_download_and_verify(idx: int, kid: str, out_dir: Path) -> tuple[bool, int, str]:
    """Download Kaggle output into staging/out_dir and verify strictly; stdout is never treated as success."""
    out_dir.mkdir(parents=True, exist_ok=True)
    staging_dir = STAGING_ROOT / f"b{idx}"
    staging_dir.mkdir(parents=True, exist_ok=True)

    # First check if already valid locally
    ok_local, reason_local, vids_local = verify_batch_output(idx, out_dir)
    if ok_local:
        return True, len(vids_local), reason_local

    proc = _run_kaggle(["kernels", "output", kid, "-p", str(staging_dir)], check=False)
    if proc.returncode != 0:
        err_snip = (proc.stderr or proc.stdout or "").strip()[:240]
        return False, 0, f"kaggle_cli_rc={proc.returncode}:{err_snip}"

    pred_in_staging = _find_prediction_jsonl(idx, staging_dir)
    if pred_in_staging is not None:
        canonical = out_dir / f"predictions_b{idx}.jsonl"
        shutil.copy2(pred_in_staging, canonical)
    # Also copy kernel log if present
    for log_cand in staging_dir.glob("*.log"):
        shutil.copy2(log_cand, out_dir / log_cand.name)

    ok, reason, vids = verify_batch_output(idx, out_dir)
    return ok, len(vids), reason


def verify_all_408_outputs() -> tuple[bool, str]:
    all_ids: set[str] = set()
    for i in range(1, 7):
        ok, reason, vids = verify_batch_output(i, OUT_ROOT / f"b{i}")
        if not ok:
            return False, f"batch_{i}_invalid:{reason}"
        overlap = all_ids & vids
        if overlap:
            return False, f"cross_batch_duplicate_video_ids:{sorted(overlap)[:5]}"
        all_ids.update(vids)
    if len(all_ids) != TOTAL_EXPECTED_VIDEOS:
        return False, f"global_video_count_mismatch:got={len(all_ids)}_expected={TOTAL_EXPECTED_VIDEOS}"
    return True, f"verified_{len(all_ids)}_unique_videos_all_9_configs"


def write_status(
    state: dict[int, str],
    gpu_retries: dict[int, int],
    dl_retries: dict[int, int],
    phase: str,
    hb_count: int,
    start_ts: float,
    blocker: str | None = None,
    exit_reason: str | None = None,
) -> None:
    now_str = time.strftime("%Y-%m-%dT%H:%M:%S")
    hb_line = f"{now_str} pid={os.getpid()} hb={hb_count}\n"
    HB_FILE.write_text(hb_line, encoding="utf-8")
    try:
        REPO_HB_FILE.write_text(hb_line, encoding="utf-8")
    except OSError:
        pass
    payload = {
        "pid": os.getpid(),
        "phase": phase,
        "updated_at": now_str,
        "heartbeat_count": hb_count,
        "uptime_s": round(time.time() - start_ts, 1),
        "batches": {f"batch_{i}": state[i] for i in range(1, 7)},
        "completed_batches": [i for i in range(1, 7) if state[i] == "VERIFIED_DONE"],
        "failed_batches": [i for i in range(1, 7) if state[i] in ("ERROR", "OUTPUT_INVALID")],
        "gpu_retries": {f"batch_{i}": gpu_retries[i] for i in range(1, 7)},
        "download_retries": {f"batch_{i}": dl_retries[i] for i in range(1, 7)},
        "blocker": blocker,
        "exit_reason": exit_reason,
    }
    atomic_write_json(LOCAL_STATUS_JSON, payload)
    atomic_write_json(STATUS_JSON, payload, non_fatal=True)


def run_orchestrator() -> int:
    LOCAL_RUNTIME.mkdir(parents=True, exist_ok=True)
    V033_DIR.mkdir(parents=True, exist_ok=True)
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    STAGING_ROOT.mkdir(parents=True, exist_ok=True)

    # Single-instance non-blocking Windows file lock
    lock_fh = LOCK_FILE.open("w", encoding="utf-8")
    try:
        msvcrt.locking(lock_fh.fileno(), msvcrt.LK_NBLCK, 1)
    except OSError:
        log("Another orchestrator instance already holds orchestrator.lock; exiting.")
        return 0

    start_ts = time.time()
    hb_count = 0
    state: dict[int, str] = {i: "PENDING" for i in range(1, 7)}
    gpu_retries: dict[int, int] = {i: 0 for i in range(1, 7)}
    dl_retries: dict[int, int] = {i: 0 for i in range(1, 7)}
    exit_reason = "normal_exit"

    try:
        PID_FILE.write_text(str(os.getpid()), encoding="utf-8")
        log(f"Persistent orchestrator started PID={os.getpid()}")

        ledger = []
        if LEDGER_JSON.is_file():
            try:
                ledger = json.loads(LEDGER_JSON.read_text(encoding="utf-8")).get("events", [])
            except Exception:
                ledger = []

        # Reconcile local outputs + live Kaggle status
        for i in range(1, 7):
            kid = f"{KAGGLE_USER}/dacn-v033-final-eval-batch-{i}"
            out_dir = OUT_ROOT / f"b{i}"
            ok_local, reason_local, _ = verify_batch_output(i, out_dir)
            if ok_local:
                state[i] = "VERIFIED_DONE"
                log(f"Reconciled batch {i}: local output verified ({reason_local}) -> VERIFIED_DONE")
                continue

            st = k_status(kid)
            if st == "complete":
                state[i] = "KAGGLE_COMPLETE"
                log(f"Reconciled batch {i}: Kaggle COMPLETE -> KAGGLE_COMPLETE (local: {reason_local})")
            elif st == "running":
                state[i] = "GPU_RUNNING"
                log(f"Reconciled batch {i}: Kaggle RUNNING -> GPU_RUNNING")
            elif st == "error":
                state[i] = "ERROR"
                log(f"Reconciled batch {i}: Kaggle ERROR without valid local output -> ERROR")
            else:
                state[i] = "PENDING"
                log(f"Reconciled batch {i}: not submitted -> PENDING")

        hb_count += 1
        write_status(state, gpu_retries, dl_retries, "ORCHESTRATING", hb_count, start_ts)
        atomic_write_json(LOCAL_LEDGER_JSON, {"state": state, "events": ledger})
        atomic_write_json(LEDGER_JSON, {"state": state, "events": ledger}, non_fatal=True)

        while any(v in ACTIVE_STATES for v in state.values()):
            # 1. Process completed Kaggle batches ready for download/retry (never resubmit GPU!)
            for i in range(1, 7):
                if state[i] in ("KAGGLE_COMPLETE", "DOWNLOAD_PENDING", "DOWNLOAD_RETRY"):
                    kid = f"{KAGGLE_USER}/dacn-v033-final-eval-batch-{i}"
                    out_dir = OUT_ROOT / f"b{i}"
                    ok_dl, n_vids, reason = k_download_and_verify(i, kid, out_dir)
                    if ok_dl:
                        state[i] = "VERIFIED_DONE"
                        log(f"Batch {i} download & verification succeeded ({reason}) -> VERIFIED_DONE")
                        ledger.append({"batch": i, "action": "verified_done", "videos": n_vids, "ts": time.strftime("%Y-%m-%dT%H:%M:%S")})
                    else:
                        dl_retries[i] += 1
                        if dl_retries[i] >= MAX_DOWNLOAD_RETRIES:
                            state[i] = "OUTPUT_INVALID"
                            log(f"Batch {i} download/validation exhausted ({dl_retries[i]}): {reason} -> OUTPUT_INVALID")
                            ledger.append({"batch": i, "action": "output_invalid", "reason": reason, "ts": time.strftime("%Y-%m-%dT%H:%M:%S")})
                        else:
                            state[i] = "DOWNLOAD_RETRY"
                            log(f"Batch {i} download retry {dl_retries[i]}/{MAX_DOWNLOAD_RETRIES}: {reason} -> DOWNLOAD_RETRY")

            # 2. Submit pending / GPU-slot-waiting batches (max 2 concurrent GPU sessions)
            running_cnt = sum(1 for v in state.values() if v == "GPU_RUNNING")
            for i in range(1, 7):
                if state[i] in ("PENDING", "WAITING_FOR_GPU_SLOT") and running_cnt < 2:
                    ok, msg = k_push(i)
                    log(f"Push batch {i}: ok={ok} msg={msg[:200]}")
                    if ok:
                        state[i] = "GPU_RUNNING"
                        running_cnt += 1
                        ledger.append({"batch": i, "action": "pushed", "ts": time.strftime("%Y-%m-%dT%H:%M:%S")})
                    else:
                        low = msg.lower()
                        is_gpu_limit = ("maximum batch gpu" in low) or ("session count" in low) or ("429" in low)
                        gpu_retries[i] += 1
                        if is_gpu_limit:
                            state[i] = "WAITING_FOR_GPU_SLOT"
                            if gpu_retries[i] >= MAX_GPU_SLOT_RETRIES:
                                state[i] = "ERROR"
                                ledger.append({"batch": i, "action": "gpu_slot_retry_exhausted", "msg": msg[:300], "ts": time.strftime("%Y-%m-%dT%H:%M:%S")})
                            else:
                                time.sleep(min(30, 5 * gpu_retries[i]))
                            break
                        if gpu_retries[i] >= MAX_PUSH_RETRIES:
                            state[i] = "ERROR"
                            ledger.append({"batch": i, "action": "push_failed", "msg": msg[:300], "ts": time.strftime("%Y-%m-%dT%H:%M:%S")})
                        time.sleep(5)

            hb_count += 1
            write_status(state, gpu_retries, dl_retries, "ORCHESTRATING", hb_count, start_ts)
            atomic_write_json(LOCAL_LEDGER_JSON, {"state": state, "events": ledger})
            atomic_write_json(LEDGER_JSON, {"state": state, "events": ledger}, non_fatal=True)

            if not any(v in ACTIVE_STATES for v in state.values()):
                break

            # Backoff wait before next status/download cycle
            if any(v == "DOWNLOAD_RETRY" for v in state.values()):
                max_dl = max((dl_retries[i] for i in range(1, 7) if state[i] == "DOWNLOAD_RETRY"), default=1)
                time.sleep(min(60, 10 * max_dl))
            else:
                time.sleep(25)

            # 3. Poll GPU_RUNNING batches
            for i in range(1, 7):
                if state[i] == "GPU_RUNNING":
                    kid = f"{KAGGLE_USER}/dacn-v033-final-eval-batch-{i}"
                    st = k_status(kid)
                    if st == "complete":
                        state[i] = "KAGGLE_COMPLETE"
                        log(f"Batch {i} Kaggle status COMPLETE -> KAGGLE_COMPLETE")
                    elif st == "error":
                        out_dir = OUT_ROOT / f"b{i}"
                        _run_kaggle(["kernels", "output", kid, "-p", str(out_dir)], check=False)
                        state[i] = "ERROR"
                        log(f"Batch {i} ERROR on Kaggle; logs downloaded to {out_dir}")
                        ledger.append({"batch": i, "action": "error", "ts": time.strftime("%Y-%m-%dT%H:%M:%S")})

            hb_count += 1
            write_status(state, gpu_retries, dl_retries, "ORCHESTRATING", hb_count, start_ts)
            atomic_write_json(LOCAL_LEDGER_JSON, {"state": state, "events": ledger})
            atomic_write_json(LEDGER_JSON, {"state": state, "events": ledger}, non_fatal=True)

        if all(v == "VERIFIED_DONE" for v in state.values()):
            ok_all, global_msg = verify_all_408_outputs()
            log(f"Global 408-video verification: ok={ok_all} detail={global_msg}")
            if not ok_all:
                exit_reason = "global_validation_failed"
                atomic_write_json(BLOCKER_FILE, {"blocker": global_msg, "state": state})
                write_status(state, gpu_retries, dl_retries, "BLOCKED", hb_count, start_ts, blocker=global_msg, exit_reason=exit_reason)
                return 1

            log("All 6 batches VERIFIED_DONE (408 unique videos). Running aggregate_v033_final_results.py...")
            env = {**os.environ, "PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8"}
            raw_agg = subprocess.run(
                [sys.executable, "-X", "utf8", "-B", str(ROOT / "scripts/aggregate_v033_final_results.py")],
                cwd=str(ROOT),
                capture_output=True,
                text=False,
                env=env,
            )
            agg_out = _decode_subprocess_bytes(raw_agg.stdout).strip()
            agg_err = _decode_subprocess_bytes(raw_agg.stderr).strip()
            log(f"Aggregation exit={raw_agg.returncode} out={agg_out}")
            if raw_agg.returncode == 0 and (V033_DIR / "final_eval_aggregated_v033.json").is_file():
                DONE_MARKER.write_text(
                    f"COMPLETED at {time.strftime('%Y-%m-%dT%H:%M:%S')} ({global_msg})\n",
                    encoding="utf-8",
                )
                exit_reason = "completed_all_6_batches"
                write_status(state, gpu_retries, dl_retries, "COMPLETED", hb_count, start_ts, exit_reason=exit_reason)
                return 0
            exit_reason = "aggregation_failed"
            blocker_msg = (agg_err or agg_out)[:400]
            atomic_write_json(BLOCKER_FILE, {"blocker": blocker_msg, "state": state})
            write_status(state, gpu_retries, dl_retries, "AGGREGATION_FAILED", hb_count, start_ts, blocker=blocker_msg, exit_reason=exit_reason)
            return 1

        blocker = f"Batches failed/invalid: {[(i, v) for i, v in state.items() if v in ('ERROR', 'OUTPUT_INVALID')]}"
        exit_reason = "blocked_batch_error"
        atomic_write_json(BLOCKER_FILE, {"blocker": blocker, "state": state})
        write_status(state, gpu_retries, dl_retries, "BLOCKED", hb_count, start_ts, blocker=blocker, exit_reason=exit_reason)
        log(f"STOPPED WITH BLOCKER: {blocker}")
        return 1
    except Exception as exc:
        exit_reason = f"exception:{type(exc).__name__}"
        tb = traceback.format_exc()
        log(f"UNHANDLED EXCEPTION: {tb}")
        atomic_write_json(BLOCKER_FILE, {"blocker": str(exc), "traceback": tb[-1000:], "state": state})
        write_status(state, gpu_retries, dl_retries, "CRASHED", hb_count, start_ts, blocker=str(exc), exit_reason=exit_reason)
        return 1
    finally:
        log(f"Orchestrator exiting (reason={exit_reason})")
        try:
            msvcrt.locking(lock_fh.fileno(), msvcrt.LK_UNLCK, 1)
            lock_fh.close()
        except Exception:
            pass


if __name__ == "__main__":
    raise SystemExit(run_orchestrator())
