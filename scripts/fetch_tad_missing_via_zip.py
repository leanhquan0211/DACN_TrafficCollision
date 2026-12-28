from __future__ import annotations

import json
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PLAN_PATH = ROOT / "outputs" / "data_audits" / "v028_global_inventory_and_cohorts" / "tad_cohort_bc_fetch_plan.json"
RAW_ROOT = ROOT / "data_raw" / "tad" / "public_selected"
TMP_ZIP = ROOT / ".tmp" / "tad_public_full.zip"
REPORT_PATH = ROOT / "outputs" / "data_audits" / "v029_tad_cohort_bc_fetch" / "tad_full_zip_extract_report.json"


def main() -> int:
    plan = json.loads(PLAN_PATH.read_text(encoding="utf-8"))
    url = plan["source_url"]
    missing = [
        m for m in plan["members"]
        if not (RAW_ROOT / m["path"]).is_file()
    ]
    print(f"Missing members to extract: {len(missing)}")
    if not missing:
        print("All planned members already exist on disk.")
        return 0

    TMP_ZIP.parent.mkdir(parents=True, exist_ok=True)
    if not TMP_ZIP.exists() or TMP_ZIP.stat().st_size < 1_000_000_000:
        print(f"Downloading full TAD ZIP via curl.exe -> {TMP_ZIP}")
        cmd = [
            "curl.exe", "-L", "--fail", "--retry", "3", "--retry-delay", "5",
            "-C", "-", "-o", str(TMP_ZIP), url,
        ]
        res = subprocess.run(cmd)
        if res.returncode != 0:
            print(f"curl.exe failed with code {res.returncode}")
            return res.returncode

    with TMP_ZIP.open("rb") as f:
        sig = f.read(4)
    if sig != b"PK\x03\x04":
        print(f"ERROR: Downloaded file is not a valid ZIP (header={sig!r})")
        return 2

    extracted = []
    errors = []
    with zipfile.ZipFile(TMP_ZIP, "r") as zf:
        for m in missing:
            zp = m["path"]
            info = zf.getinfo(zp)
            if info.file_size != int(m["size_bytes"]) or f"{info.CRC:08x}" != str(m["crc32"]).lower():
                errors.append({"path": zp, "reason": "zip_metadata_mismatch"})
                continue
            out_file = RAW_ROOT / zp
            out_file.parent.mkdir(parents=True, exist_ok=True)
            data = zf.read(zp)
            if len(data) != int(m["size_bytes"]):
                errors.append({"path": zp, "reason": "size_mismatch"})
                continue
            out_file.write_bytes(data)
            extracted.append(zp)

    report = {
        "requested_missing": len(missing),
        "extracted_ok": len(extracted),
        "errors": errors,
        "zip_deleted": False,
    }
    if not errors:
        TMP_ZIP.unlink(missing_ok=True)
        report["zip_deleted"] = True

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"requested_missing": len(missing), "extracted_ok": len(extracted), "errors": len(errors), "zip_deleted": report["zip_deleted"]}))
    return 0 if not errors else 1


if __name__ == "__main__":
    raise SystemExit(main())
