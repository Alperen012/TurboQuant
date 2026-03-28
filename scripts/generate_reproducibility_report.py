"""Generate a reproducibility report with environment fingerprint and benchmark snapshots."""

from __future__ import annotations

import json
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path


def _run_capture(cmd: list[str]) -> tuple[int, str, str]:
    p = subprocess.run(cmd, capture_output=True, text=True)
    return p.returncode, p.stdout.strip(), p.stderr.strip()


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    reports_dir = root / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)

    long_json = reports_dir / "long_context_validation.json"

    rc1, out1, err1 = _run_capture([sys.executable, "benchmarks/run_benchmarks.py", "--smoke"])
    rc2, out2, err2 = _run_capture([sys.executable, "benchmarks/compat_turboquant_pytorch.py"])
    rc3, out3, err3 = _run_capture(
        [
            sys.executable,
            "benchmarks/validate_long_context.py",
            "--output-json",
            str(long_json),
        ]
    )

    long_payload = {}
    if long_json.exists():
        long_payload = json.loads(long_json.read_text(encoding="utf-8"))

    timestamp = datetime.now(timezone.utc).isoformat()

    report_md = f"""# TurboQuant Reproducibility Report\n\nGenerated: {timestamp}\n\n## Environment\n\n- OS: {platform.platform()}\n- Python: {sys.version.split()[0]}\n- Processor: {platform.processor() or 'unknown'}\n\n## Benchmark Smoke (`benchmarks/run_benchmarks.py --smoke`)\n\n- Exit code: {rc1}\n\n```text\n{out1 or err1}\n```\n\n## Compatibility Benchmark (`benchmarks/compat_turboquant_pytorch.py`)\n\n- Exit code: {rc2}\n\n```text\n{out2 or err2}\n```\n\n## Long-Context Validation (`benchmarks/validate_long_context.py`)\n\n- Exit code: {rc3}\n\n```text\n{out3 or err3}\n```\n\n## Long-Context JSON Snapshot\n\n```json\n{json.dumps(long_payload, indent=2)}\n```\n"""

    (reports_dir / "baseline_report.md").write_text(report_md, encoding="utf-8")


if __name__ == "__main__":
    main()
