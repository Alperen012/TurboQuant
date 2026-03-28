import importlib.util
import json
import subprocess
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = REPO_ROOT / "scripts" / "run_llamacpp_mvp_benchmark.py"


def _load_runner_module():
    spec = importlib.util.spec_from_file_location("llamacpp_runner", SCRIPT_PATH)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_extract_tokens_per_s_mean_of_samples():
    mod = _load_runner_module()
    parsed = {
        "samples": [
            {"value": 100.0, "std": 1.0},
            {"value": 200.0, "std": 2.0},
        ]
    }

    tps = mod._extract_tokens_per_s(parsed)
    assert tps == 150.0


def test_extract_peak_gpu_mem_from_text():
    mod = _load_runner_module()
    text = "some log... peak gpu mem: 1536 MiB ... done"
    mem_mb = mod._extract_peak_gpu_mem_mb_from_text(text)
    assert mem_mb == 1536.0


def test_compute_quality_metric_from_variant_keyed_json(tmp_path: Path):
    mod = _load_runner_module()

    payload = {
        "turbo3": {"quality_metric": 0.91},
        "turbo4": {"quality_metric": 0.92},
    }
    payload_path = tmp_path / "quality.json"
    payload_path.write_text(json.dumps(payload), encoding="utf-8")

    cfg = {
        "quality_metric_file": str(payload_path),
        "quality_metric_key": "quality_metric",
        "quality_metric_name": "task_score",
    }
    metric = mod._compute_quality_metric(cfg, {"name": "turbo4"})

    assert metric["quality_metric"] == 0.92
    assert metric["quality_metric_name"] == "task_score"
    assert metric["quality_metric_source"].startswith("file:")


def test_dry_run_compare_summary_has_required_metric_keys(tmp_path: Path):
    config_path = tmp_path / "compare.json"
    out_dir = tmp_path / "reports"

    config = {
        "binary_path": "C:/nonexistent/llama-bench.exe",
        "model_path": "C:/nonexistent/model.gguf",
        "gpu_layers": 99,
        "flash_attention": True,
        "threads": 8,
        "prefill_tokens": [128],
        "decode_tokens": 8,
        "vram_probe_mode": "off",
        "quality_metric_file": "",
        "quality_metric_key": "quality_metric",
        "quality_metric_name": "quality_metric",
        "extra_args": [],
        "compare_variants": [
            {"name": "baseline_q8", "cache_type_k": "q8_0", "cache_type_v": "q8_0"},
            {"name": "turbo3", "cache_type_k": "turbo3", "cache_type_v": "turbo3"},
        ],
    }
    config_path.write_text(json.dumps(config), encoding="utf-8")

    proc = subprocess.run(
        [
            sys.executable,
            str(SCRIPT_PATH),
            "--config",
            str(config_path),
            "--compare",
            "--dry-run",
            "--output-dir",
            str(out_dir),
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )

    assert proc.returncode == 0, proc.stderr

    summaries = sorted(out_dir.glob("*-summary.json"))
    assert summaries, "summary json was not generated"
    summary = json.loads(summaries[-1].read_text(encoding="utf-8"))

    assert summary.get("comparison_axes") == ["tokens_per_s", "peak_gpu_mem_mb", "quality_metric"]
    for row in summary.get("rows", []):
        assert "tokens_per_s" in row
        assert "peak_gpu_mem_mb" in row
        assert "quality_metric" in row


def test_dry_run_compare_emit_compare_md_creates_table(tmp_path: Path):
    config_path = tmp_path / "compare.json"
    out_dir = tmp_path / "reports"

    config = {
        "binary_path": "C:/nonexistent/llama-bench.exe",
        "model_path": "C:/nonexistent/model.gguf",
        "gpu_layers": 99,
        "flash_attention": True,
        "threads": 8,
        "prefill_tokens": [128],
        "decode_tokens": 8,
        "vram_probe_mode": "off",
        "quality_metric_file": "",
        "quality_metric_key": "quality_metric",
        "quality_metric_name": "quality_metric",
        "extra_args": [],
        "compare_variants": [
            {"name": "baseline_q8", "cache_type_k": "q8_0", "cache_type_v": "q8_0"},
            {"name": "turbo3", "cache_type_k": "turbo3", "cache_type_v": "turbo3"},
        ],
    }
    config_path.write_text(json.dumps(config), encoding="utf-8")

    proc = subprocess.run(
        [
            sys.executable,
            str(SCRIPT_PATH),
            "--config",
            str(config_path),
            "--compare",
            "--dry-run",
            "--output-dir",
            str(out_dir),
            "--emit-compare-md",
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )

    assert proc.returncode == 0, proc.stderr

    reports = sorted(out_dir.glob("*-compare.md"))
    assert reports, "compare markdown was not generated"
    report = reports[-1].read_text(encoding="utf-8")
    assert "| variant | tokens/s | peak_gpu_mem_mb | quality_metric |" in report
    assert "| baseline_q8 | null | null | null |" in report
    assert "Winner (tokens/s, max): n/a" in report
    assert "Winner (peak_gpu_mem_mb, min): n/a" in report
    assert "Winner (quality_metric, max): n/a" in report


def test_require_real_turbo_strict_violation_exits_3_and_marks_paper_incomplete(tmp_path: Path):
    config_path = tmp_path / "strict_compare.json"
    out_dir = tmp_path / "strict_reports"

    config = {
        "binary_path": sys.executable,
        "model_path": str(SCRIPT_PATH),
        "gpu_layers": 99,
        "flash_attention": True,
        "threads": 8,
        "prefill_tokens": [128],
        "decode_tokens": 8,
        "vram_probe_mode": "off",
        "quality_metric_file": "",
        "quality_metric_key": "quality_metric",
        "quality_metric_name": "quality_metric",
        "extra_args": [],
        "compare_variants": [
            {"name": "baseline_q8", "cache_type_k": "q8_0", "cache_type_v": "q8_0"},
            {"name": "turbo3", "cache_type_k": "turbo3", "cache_type_v": "turbo3"},
        ],
    }
    config_path.write_text(json.dumps(config), encoding="utf-8")

    proc = subprocess.run(
        [
            sys.executable,
            str(SCRIPT_PATH),
            "--config",
            str(config_path),
            "--compare",
            "--require-real-turbo",
            "--output-dir",
            str(out_dir),
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )

    assert proc.returncode == 3

    summaries = sorted(out_dir.glob("*-summary.json"))
    assert summaries, "summary json was not generated"
    summary = json.loads(summaries[-1].read_text(encoding="utf-8"))

    assert summary.get("strict_violations"), "strict_violations must be non-empty"
    assert summary.get("paper_proof_incomplete") is True
    reasons = summary.get("paper_proof_incomplete_reasons", [])
    assert isinstance(reasons, list)
    assert reasons, "paper_proof_incomplete_reasons must be non-empty"
