"""Tests for turbo telemetry parsing, structured probe output, and strict gate enhancements."""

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


def test_parse_turbo_telemetry_extracts_fields():
    """Verify parsing of structured turbo_telemetry lines from stderr."""
    mod = _load_runner_module()
    stderr = (
        "some log line...\n"
        "turbo_telemetry: requested=turbo3 effective=turbo3 mode=dedicated\n"
        "turbo_telemetry: requested=turbo4 effective=q5_0 mode=proxy\n"
        "other log output\n"
    )
    result = mod._parse_turbo_telemetry(stderr)

    assert "turbo3" in result
    assert result["turbo3"]["requested"] == "turbo3"
    assert result["turbo3"]["effective"] == "turbo3"
    assert result["turbo3"]["mode"] == "dedicated"

    assert "turbo4" in result
    assert result["turbo4"]["requested"] == "turbo4"
    assert result["turbo4"]["effective"] == "q5_0"
    assert result["turbo4"]["mode"] == "proxy"


def test_parse_turbo_telemetry_empty_on_no_match():
    """Returns empty dict when no telemetry lines are present."""
    mod = _load_runner_module()

    assert mod._parse_turbo_telemetry("") == {}
    assert mod._parse_turbo_telemetry("some random stderr output\n") == {}
    assert mod._parse_turbo_telemetry("warning: turbo3 is an alias to q4_0\n") == {}


def test_parse_kv_type_probe_structured():
    """Verify structured parsing of --list-kv-cache-types output."""
    mod = _load_runner_module()

    # Simple format
    simple_output = "turbo3 : real\nturbo4 : proxy\nq8_0 : real\n"
    result = mod._parse_kv_type_probe_output(simple_output)

    assert result["turbo3"]["mode"] == "real"
    assert result["turbo3"]["backend"] == "unknown"
    assert result["turbo4"]["mode"] == "proxy"
    assert result["q8_0"]["mode"] == "real"

    # Structured format
    structured_output = (
        "turbo3 : mode=dedicated backend=ggml-turbo-quant\n"
        "turbo4 : mode=dedicated backend=ggml-turbo-quant\n"
    )
    result2 = mod._parse_kv_type_probe_output(structured_output)

    assert result2["turbo3"]["mode"] == "dedicated"
    assert result2["turbo3"]["backend"] == "ggml-turbo-quant"
    assert result2["turbo4"]["mode"] == "dedicated"


def test_strict_violation_on_telemetry_mismatch(tmp_path: Path):
    """Verify that --require-real-turbo triggers violation when telemetry shows mismatch."""
    config_path = tmp_path / "telemetry_strict.json"
    out_dir = tmp_path / "reports"

    config = {
        "binary_path": sys.executable,
        "model_path": str(SCRIPT_PATH),
        "gpu_layers": 99,
        "flash_attention": True,
        "threads": 8,
        "prefill_tokens": [128],
        "decode_tokens": 8,
        "vram_probe_mode": "off",
        "turbo_telemetry_enabled": True,
        "quality_metric_file": "",
        "quality_metric_key": "quality_metric",
        "quality_metric_name": "quality_metric",
        "extra_args": [],
        "compare_variants": [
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

    # Should fail with exit code 3 (strict violation) since the binary
    # (python.exe) won't emit valid turbo telemetry.
    assert proc.returncode == 3

    summaries = sorted(out_dir.glob("*-summary.json"))
    assert summaries, "summary json was not generated"
    summary = json.loads(summaries[-1].read_text(encoding="utf-8"))

    assert summary.get("strict_violations"), "strict_violations must be non-empty"


def test_precheck_turbo_implementation_mode():
    """Verify turbo_implementation_mode field in precheck output."""
    mod = _load_runner_module()

    # When binary doesn't exist, mode should be unknown.
    cfg = {
        "binary_path": "C:/nonexistent/llama-bench.exe",
        "model_path": "C:/nonexistent/model.gguf",
    }
    result = mod._precheck(cfg)

    assert "turbo_implementation_mode" in result
    assert result["turbo_implementation_mode"] in {"unknown", "proxy", "dedicated"}
    # Since binary doesn't exist, should be unknown.
    assert result["turbo_implementation_mode"] == "unknown"


def test_compare_md_includes_effective_type_column():
    """Verify markdown table has effective_type column when telemetry is available."""
    mod = _load_runner_module()

    summary = {
        "run_id": "test-123",
        "compare_mode": True,
        "dry_run": False,
        "rows": [
            {
                "variant": "baseline_q8",
                "tokens_per_s": 150.0,
                "peak_gpu_mem_mb": 2048.0,
                "quality_metric": 0.95,
                "effective_cache_type_k": "q8_0",
                "effective_cache_type_v": "q8_0",
                "turbo_telemetry": {},
            },
            {
                "variant": "turbo3",
                "tokens_per_s": 140.0,
                "peak_gpu_mem_mb": 1024.0,
                "quality_metric": 0.94,
                "effective_cache_type_k": "turbo3",
                "effective_cache_type_v": "turbo3",
                "turbo_telemetry": {
                    "turbo3": {
                        "requested": "turbo3",
                        "effective": "turbo3",
                        "mode": "dedicated",
                    }
                },
            },
        ],
    }

    markdown = mod._build_compare_markdown(summary, Path("test-summary.json"))

    assert "| effective_type |" in markdown
    assert "| turbo3 |" in markdown
    assert "| q8_0 |" in markdown
