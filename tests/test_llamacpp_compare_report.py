import json
import subprocess
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = REPO_ROOT / "scripts" / "generate_llamacpp_compare_report.py"


def test_generate_compare_report_from_summary_json(tmp_path: Path):
    summary_path = tmp_path / "20260328-123000-summary.json"
    output_md = tmp_path / "compare.md"

    summary_payload = {
        "run_id": "20260328-123000",
        "compare_mode": True,
        "dry_run": False,
        "rows": [
            {
                "variant": "baseline_q8",
                "tokens_per_s": 145.5,
                "peak_gpu_mem_mb": 4096.0,
                "quality_metric": 0.92,
            },
            {
                "variant": "turbo3",
                "tokens_per_s": None,
                "peak_gpu_mem_mb": None,
                "quality_metric": None,
            },
        ],
    }
    summary_path.write_text(json.dumps(summary_payload), encoding="utf-8")

    proc = subprocess.run(
        [
            sys.executable,
            str(SCRIPT_PATH),
            "--summary-json",
            str(summary_path),
            "--output-md",
            str(output_md),
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )

    assert proc.returncode == 0, proc.stderr
    assert output_md.exists()

    report = output_md.read_text(encoding="utf-8")
    assert "| variant | tokens/s | peak_gpu_mem_mb | quality_metric |" in report
    assert "| baseline_q8 | 145.500 | 4096.000 | 0.920 |" in report
    assert "| turbo3 | null | null | null |" in report
    assert "Winner (tokens/s, max): `baseline_q8` (145.500)" in report
    assert "Winner (peak_gpu_mem_mb, min): `baseline_q8` (4096.000)" in report
    assert "Winner (quality_metric, max): `baseline_q8` (0.920)" in report


def test_generate_compare_report_from_latest_summary_in_dir(tmp_path: Path):
    reports_dir = tmp_path / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)

    older = reports_dir / "20260328-110000-summary.json"
    newer = reports_dir / "20260328-120000-summary.json"

    older.write_text(json.dumps({"run_id": "old", "rows": []}), encoding="utf-8")
    newer.write_text(
        json.dumps(
            {
                "run_id": "new",
                "rows": [
                    {
                        "variant": "turbo4",
                        "tokens_per_s": 123.456,
                        "peak_gpu_mem_mb": 2048.0,
                        "quality_metric": 0.88,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    proc = subprocess.run(
        [
            sys.executable,
            str(SCRIPT_PATH),
            "--summary-dir",
            str(reports_dir),
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )

    assert proc.returncode == 0, proc.stderr
    expected_report = reports_dir / "20260328-120000-compare.md"
    assert expected_report.exists()

    report = expected_report.read_text(encoding="utf-8")
    assert "Run ID: `new`" in report
    assert "| turbo4 | 123.456 | 2048.000 | 0.880 |" in report
    assert "Winner (tokens/s, max): `turbo4` (123.456)" in report
    assert "Winner (peak_gpu_mem_mb, min): `turbo4` (2048.000)" in report
    assert "Winner (quality_metric, max): `turbo4` (0.880)" in report
