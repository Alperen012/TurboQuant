"""Run Phase-1 llama.cpp TurboQuant MVP benchmark from JSON config.

This script is repository-local orchestration only.
It does not patch or build llama.cpp itself.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import re
import shlex
import subprocess
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[1]

# High-level rollout steps to reach real (non-proxy) TurboQuant backend behavior.
REAL_TURBO_STEPS: list[str] = [
    "Add dedicated TurboQuant GGML types (no proxy aliases)",
    "Implement KV encode/decode kernels for turbo3/turbo4",
    "Remove proxy mapping and pass --require-real-turbo benchmark gate",
]


def _resolve_repo_path(path_like: str) -> Path:
    p = Path(path_like)
    if p.is_absolute():
        return p
    return REPO_ROOT / p


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _ensure_list_int(value: Any, name: str) -> list[int]:
    if not isinstance(value, list) or not all(isinstance(x, int) for x in value):
        raise ValueError(f"{name} must be a list[int]")
    return list(value)


def _build_command(cfg: dict[str, Any], require_real_turbo: bool = False) -> list[str]:
    binary_path = str(cfg["binary_path"])
    model_path = str(cfg["model_path"])
    cache_k = str(cfg.get("cache_type_k", "turbo3"))
    cache_v = str(cfg.get("cache_type_v", "turbo3"))
    gpu_layers = int(cfg.get("gpu_layers", 99))
    flash_attention = bool(cfg.get("flash_attention", True))
    threads = int(cfg.get("threads", 8))
    prefill_tokens = _ensure_list_int(cfg.get("prefill_tokens", [8192]), "prefill_tokens")
    decode_tokens = int(cfg.get("decode_tokens", 128))
    extra_args = cfg.get("extra_args", [])
    if not isinstance(extra_args, list) or not all(isinstance(x, str) for x in extra_args):
        raise ValueError("extra_args must be a list[str]")

    # llama-bench periodic grid format: -pg <prefill>,<decode>
    pg_values = [f"{p},{decode_tokens}" for p in prefill_tokens]

    cmd = [
        binary_path,
        "-m",
        model_path,
        "-ctk",
        cache_k,
        "-ctv",
        cache_v,
        "-ngl",
        str(gpu_layers),
        "-t",
        str(threads),
        "-n",
        str(decode_tokens),
        "-p",
        "0",
    ]

    if flash_attention:
        cmd.extend(["-fa", "1"])

    for pg in pg_values:
        cmd.extend(["-pg", pg])

    if require_real_turbo:
        cmd.append("--require-real-turbo")

    cmd.extend(extra_args)
    return cmd


def _run_help_probe(binary_path: str) -> str:
    try:
        proc = subprocess.run(
            [binary_path, "--help"],
            capture_output=True,
            text=True,
            check=False,
            timeout=10,
        )
        return (proc.stdout or "") + "\n" + (proc.stderr or "")
    except Exception:
        return ""


def _run_kv_type_probe(binary_path: str) -> str:
    try:
        proc = subprocess.run(
            [binary_path, "--list-kv-cache-types"],
            capture_output=True,
            text=True,
            check=False,
            timeout=10,
        )
        return (proc.stdout or "") + "\n" + (proc.stderr or "")
    except Exception:
        return ""


def _parse_kv_type_probe_output(raw: str) -> dict[str, dict[str, str]]:
    """Parse structured --list-kv-cache-types output into a per-type dict.

    Handles two formats:
    - Simple:     turbo3 : real
    - Structured: turbo3 : mode=dedicated backend=ggml-turbo-quant

    Returns: {"turbo3": {"mode": "real", "backend": "unknown"}, ...}
    """
    result: dict[str, dict[str, str]] = {}
    for line in raw.splitlines():
        line = line.strip()
        if not line:
            continue

        # Match "type_name : fields..."
        m = re.match(r"^\s*(\S+)\s*:\s*(.+)$", line)
        if not m:
            continue

        type_name = m.group(1).strip().lower()
        fields_str = m.group(2).strip()

        # Try structured key=value format first
        kv_pairs = dict(re.findall(r"(\w+)\s*=\s*(\S+)", fields_str))
        if kv_pairs:
            result[type_name] = {
                "mode": kv_pairs.get("mode", fields_str.lower()),
                "backend": kv_pairs.get("backend", "unknown"),
            }
        else:
            # Simple format: just a mode string
            result[type_name] = {
                "mode": fields_str.lower(),
                "backend": "unknown",
            }

    return result


def _parse_turbo_telemetry(stderr: str) -> dict[str, Any]:
    """Extract runtime turbo type telemetry from stderr.

    Expected format (emitted by llama.cpp fork):
        turbo_telemetry: requested=turbo3 effective=turbo3 mode=dedicated
        turbo_telemetry: requested=turbo4 effective=q5_0 mode=proxy

    Returns dict of dicts keyed by requested type, e.g.:
    {
        "turbo3": {"requested": "turbo3", "effective": "turbo3", "mode": "dedicated"},
    }
    """
    result: dict[str, Any] = {}
    for m in re.finditer(
        r"turbo_telemetry:\s*"
        r"requested\s*=\s*(\S+)\s+"
        r"effective\s*=\s*(\S+)\s+"
        r"mode\s*=\s*(\S+)",
        stderr,
        flags=re.IGNORECASE,
    ):
        requested = m.group(1).strip().lower()
        effective = m.group(2).strip().lower()
        mode = m.group(3).strip().lower()
        result[requested] = {
            "requested": requested,
            "effective": effective,
            "mode": mode,
        }
    return result


def _precheck(cfg: dict[str, Any]) -> dict[str, Any]:
    binary_path = Path(str(cfg["binary_path"]))
    model_path = Path(str(cfg["model_path"]))

    help_text = _run_help_probe(str(binary_path)) if binary_path.exists() else ""
    kv_probe_text = _run_kv_type_probe(str(binary_path)) if binary_path.exists() else ""
    help_lower = help_text.lower()

    ctk_like = ("-ctk" in help_lower) or ("cache-type-k" in help_lower)
    ctv_like = ("-ctv" in help_lower) or ("cache-type-v" in help_lower)

    warnings: list[str] = []
    errors: list[str] = []

    if not binary_path.exists():
        errors.append(f"binary_path does not exist: {binary_path}")
    if not model_path.exists():
        errors.append(f"model_path does not exist: {model_path}")

    if binary_path.exists() and help_text:
        if not ctk_like:
            warnings.append("Could not confirm -ctk/cache-type-k support from --help output")
        if not ctv_like:
            warnings.append("Could not confirm -ctv/cache-type-v support from --help output")
    elif binary_path.exists() and not help_text:
        warnings.append("Could not read --help output for feature probing")

    # Parse structured probe output if available.
    probe_types = _parse_kv_type_probe_output(kv_probe_text) if kv_probe_text else {}

    turbo3_mode = "unknown"
    turbo4_mode = "unknown"
    if probe_types:
        turbo3_mode = probe_types.get("turbo3", {}).get("mode", "unknown")
        turbo4_mode = probe_types.get("turbo4", {}).get("mode", "unknown")
    elif kv_probe_text:
        # Fallback to legacy regex parsing.
        m3 = re.search(r"^\s*turbo3\s*:\s*(.+)$", kv_probe_text, flags=re.IGNORECASE | re.MULTILINE)
        m4 = re.search(r"^\s*turbo4\s*:\s*(.+)$", kv_probe_text, flags=re.IGNORECASE | re.MULTILINE)
        if m3:
            turbo3_mode = m3.group(1).strip().lower()
        if m4:
            turbo4_mode = m4.group(1).strip().lower()
    else:
        if "--list-kv-cache-types" not in help_lower:
            warnings.append("Binary does not expose --list-kv-cache-types capability probe")

    turbo_real_available = turbo3_mode in {"real", "dedicated"} and turbo4_mode in {"real", "dedicated"}

    # Determine turbo implementation mode from available evidence.
    if turbo_real_available:
        turbo_implementation_mode = "dedicated"
    elif turbo3_mode in {"proxy", "alias"} or turbo4_mode in {"proxy", "alias"}:
        turbo_implementation_mode = "proxy"
    elif "proxy alias" in help_lower or "temporary alias" in help_lower:
        turbo_implementation_mode = "proxy"
    else:
        turbo_implementation_mode = "unknown"

    return {
        "binary_path": str(binary_path),
        "binary_exists": binary_path.exists(),
        "model_path": str(model_path),
        "model_exists": model_path.exists(),
        "flag_probe": {
            "ctk_like": bool(ctk_like),
            "ctv_like": bool(ctv_like),
        },
        "kv_type_probe": {
            "has_probe_output": bool(kv_probe_text),
            "turbo3_mode": turbo3_mode,
            "turbo4_mode": turbo4_mode,
            "turbo_real_available": turbo_real_available,
            "probe_types": probe_types,
            "raw": kv_probe_text,
        },
        "turbo_implementation_mode": turbo_implementation_mode,
        "warnings": warnings,
        "errors": errors,
        "ok": len(errors) == 0,
    }


def _parse_bench_output(stdout: str) -> dict[str, Any]:
    # Keep parser resilient: extract all floating t/s style cells from table lines.
    # Example tokens in output: 189.67 ± 1.98
    # On some Windows terminals, "±" can appear as "Â±" due to codepage mismatch.
    normalized = stdout.replace("Â±", "±")
    matches = re.findall(r"([0-9]+(?:\.[0-9]+)?)\s*±\s*([0-9]+(?:\.[0-9]+)?)", normalized)
    parsed = [
        {"value": float(v), "std": float(s)}
        for (v, s) in matches
    ]

    return {
        "sample_count": len(parsed),
        "samples": parsed,
        "has_measurements": len(parsed) > 0,
    }


def _extract_tokens_per_s(parsed: dict[str, Any]) -> float | None:
    samples = parsed.get("samples", [])
    if not isinstance(samples, list):
        return None

    values: list[float] = []
    for sample in samples:
        if not isinstance(sample, dict):
            continue
        value = sample.get("value")
        if isinstance(value, (int, float)):
            values.append(float(value))

    if not values:
        return None
    return float(sum(values) / len(values))


def _parse_memory_value_to_mb(value: float, unit: str) -> float:
    unit_l = unit.strip().lower()
    if unit_l in {"mib", "mb"}:
        return float(value)
    if unit_l in {"gib", "gb"}:
        return float(value) * 1024.0
    return float(value)


def _extract_peak_gpu_mem_mb_from_text(text: str) -> float | None:
    if not text:
        return None

    candidates: list[float] = []

    for value_s, unit_s in re.findall(
        r"(?:peak(?:_|\s+)(?:gpu|vram)(?:_|\s+)?(?:mem(?:ory)?)?[^0-9]{0,24})([0-9]+(?:\.[0-9]+)?)\s*(mib|mb|gib|gb)",
        text,
        flags=re.IGNORECASE,
    ):
        candidates.append(_parse_memory_value_to_mb(float(value_s), unit_s))

    for value_s in re.findall(
        r"(?:peak[_\s]*(?:gpu|vram)[_\s]*mb[^0-9]{0,8})([0-9]+(?:\.[0-9]+)?)",
        text,
        flags=re.IGNORECASE,
    ):
        candidates.append(float(value_s))

    if not candidates:
        return None

    return float(max(candidates))


def _sample_nvidia_smi_memory_mb(timeout_sec: int = 2) -> float | None:
    try:
        proc = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=memory.used",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            check=False,
            timeout=timeout_sec,
        )
    except Exception:
        return None

    if proc.returncode != 0:
        return None

    values: list[float] = []
    for line in (proc.stdout or "").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            values.append(float(line))
        except ValueError:
            continue

    if not values:
        return None

    return float(max(values))


def _sample_peak_gpu_mem_mb(cfg: dict[str, Any], run_stdout: str, run_stderr: str) -> tuple[float | None, str]:
    mode = str(cfg.get("vram_probe_mode", "auto")).strip().lower()
    if mode in {"off", "none", "disabled", "false", "0"}:
        return None, "disabled"

    combined = (run_stdout or "") + "\n" + (run_stderr or "")
    parsed_peak = _extract_peak_gpu_mem_mb_from_text(combined)
    if parsed_peak is not None:
        return parsed_peak, "output-peak-parse"

    if mode in {"auto", "nvidia-smi", "nvidia", "snapshot"}:
        sampled = _sample_nvidia_smi_memory_mb()
        if sampled is not None:
            return sampled, "nvidia-smi-snapshot"

    return None, "unavailable"


def _resolve_metric_key_path(data: Any, key_path: str) -> Any:
    current: Any = data
    for part in key_path.split("."):
        if not isinstance(current, dict) or part not in current:
            return None
        current = current[part]
    return current


def _compute_quality_metric(cfg: dict[str, Any], variant: dict[str, Any]) -> dict[str, Any]:
    quality_file_raw = cfg.get("quality_metric_file")
    key_path = str(cfg.get("quality_metric_key", "quality_metric"))
    metric_name = str(cfg.get("quality_metric_name", key_path))
    variant_name = str(variant.get("name", ""))

    if not quality_file_raw:
        return {
            "quality_metric": None,
            "quality_metric_name": metric_name,
            "quality_metric_source": "not-configured",
        }

    quality_path = _resolve_repo_path(str(quality_file_raw))
    if not quality_path.exists():
        return {
            "quality_metric": None,
            "quality_metric_name": metric_name,
            "quality_metric_source": f"file-not-found:{quality_path}",
        }

    try:
        payload = json.loads(quality_path.read_text(encoding="utf-8"))
    except Exception as ex:
        return {
            "quality_metric": None,
            "quality_metric_name": metric_name,
            "quality_metric_source": f"parse-error:{type(ex).__name__}",
        }

    resolved: Any = None

    if isinstance(payload, dict):
        if variant_name and variant_name in payload:
            resolved = _resolve_metric_key_path(payload.get(variant_name), key_path)
        if resolved is None:
            resolved = _resolve_metric_key_path(payload, key_path)
    elif isinstance(payload, list):
        for item in payload:
            if not isinstance(item, dict):
                continue
            if str(item.get("variant", "")) == variant_name or str(item.get("name", "")) == variant_name:
                resolved = _resolve_metric_key_path(item, key_path)
                if resolved is not None:
                    break

    metric_value: float | None = None
    if isinstance(resolved, (int, float)):
        metric_value = float(resolved)

    return {
        "quality_metric": metric_value,
        "quality_metric_name": metric_name,
        "quality_metric_source": f"file:{quality_path}",
    }


def _detect_proxy_aliases(stderr: str) -> dict[str, str]:
    """Parse proxy alias warnings from llama-bench stderr.

    Legacy expected examples:
    - warning: turbo3 is currently a temporary alias to q4_0 (Phase-1 proxy mode)
    - warning: turbo4 is currently a temporary alias to q5_0 (Phase-1 proxy mode)
    """
    alias_map: dict[str, str] = {}

    for src, dst in re.findall(r"warning:\s*(turbo[34])\s+is\s+currently\s+a\s+temporary\s+alias\s+to\s+([a-z0-9_]+)", stderr, flags=re.IGNORECASE):
        alias_map[src.lower()] = dst.lower()

    return alias_map


def _uses_turbo_alias(variant: dict[str, Any]) -> bool:
    k = str(variant.get("cache_type_k", "")).lower()
    v = str(variant.get("cache_type_v", "")).lower()
    return (k in {"turbo3", "turbo4"}) or (v in {"turbo3", "turbo4"})


def _compute_remaining_steps(strict_violations: list[dict[str, Any]], precheck: dict[str, Any]) -> tuple[str, int]:
    """Return implementation stage and remaining step count for real turbo backend."""
    turbo_probe = precheck.get("kv_type_probe", {}) if isinstance(precheck, dict) else {}
    turbo_real_available = bool(turbo_probe.get("turbo_real_available", False))

    if strict_violations or not turbo_real_available:
        # If we still detect proxy mapping under strict mode, none of the real-backend
        # milestones are done yet from an integration gate perspective.
        return "proxy-mode", len(REAL_TURBO_STEPS)
    return "real-mode", 0


def _timestamp() -> str:
    return dt.datetime.now().strftime("%Y%m%d-%H%M%S")


def _format_metric_value(value: Any, decimals: int = 3) -> str:
    if value is None:
        return "null"
    if isinstance(value, (int, float)):
        return f"{float(value):.{decimals}f}"
    return str(value)


def _winner_by_metric(
    rows: list[dict[str, Any]],
    metric_key: str,
    mode: str,
) -> tuple[str, float] | None:
    if mode not in {"max", "min"}:
        raise ValueError("mode must be 'max' or 'min'")

    best_variant: str | None = None
    best_value: float | None = None

    for row in rows:
        if not isinstance(row, dict):
            continue
        value = row.get(metric_key)
        if not isinstance(value, (int, float)):
            continue
        value_f = float(value)
        is_better = False
        if best_value is None:
            is_better = True
        elif mode == "max" and value_f > best_value:
            is_better = True
        elif mode == "min" and value_f < best_value:
            is_better = True

        if is_better:
            best_value = value_f
            best_variant = str(row.get("variant", "unknown"))

    if best_variant is None or best_value is None:
        return None
    return best_variant, best_value


def _compute_paper_proof_incomplete_reasons(
    summary_rows: list[dict[str, Any]],
    strict_violations: list[dict[str, Any]],
) -> list[str]:
    reasons: list[str] = []

    if strict_violations:
        reasons.append("alias/proxy or strict backend rejection detected")

    if any(row.get("quality_metric") is None for row in summary_rows if isinstance(row, dict)):
        reasons.append("quality_metric missing for one or more rows")

    if any(row.get("peak_gpu_mem_mb") is None for row in summary_rows if isinstance(row, dict)):
        reasons.append("peak_gpu_mem_mb missing for one or more rows")

    return reasons


def _build_compare_markdown(summary: dict[str, Any], summary_path: Path) -> str:
    rows = summary.get("rows", [])
    if not isinstance(rows, list):
        raise ValueError("summary.rows must be a list")

    # Detect if any row has telemetry data to decide whether to show effective_type column.
    has_telemetry = any(
        isinstance(row, dict) and row.get("turbo_telemetry")
        for row in rows
    )

    lines: list[str] = []
    lines.append("# llama.cpp Compare Report")
    lines.append("")
    lines.append(f"Source summary: `{summary_path}`")
    lines.append(f"Run ID: `{summary.get('run_id', 'unknown')}`")
    lines.append(f"Compare mode: `{summary.get('compare_mode', False)}`")
    lines.append(f"Dry run: `{summary.get('dry_run', False)}`")
    lines.append("")

    if has_telemetry:
        lines.append("| variant | effective_type | tokens/s | peak_gpu_mem_mb | quality_metric |")
        lines.append("|---|---|---:|---:|---:|")
    else:
        lines.append("| variant | tokens/s | peak_gpu_mem_mb | quality_metric |")
        lines.append("|---|---:|---:|---:|")

    for row in rows:
        if not isinstance(row, dict):
            continue
        if has_telemetry:
            eff_k = row.get("effective_cache_type_k", "n/a")
            eff_v = row.get("effective_cache_type_v", "n/a")
            effective_str = f"{eff_k}/{eff_v}" if eff_k != eff_v else str(eff_k)
            lines.append(
                "| "
                f"{row.get('variant', 'unknown')} | "
                f"{effective_str} | "
                f"{_format_metric_value(row.get('tokens_per_s'))} | "
                f"{_format_metric_value(row.get('peak_gpu_mem_mb'))} | "
                f"{_format_metric_value(row.get('quality_metric'))} |"
            )
        else:
            lines.append(
                "| "
                f"{row.get('variant', 'unknown')} | "
                f"{_format_metric_value(row.get('tokens_per_s'))} | "
                f"{_format_metric_value(row.get('peak_gpu_mem_mb'))} | "
                f"{_format_metric_value(row.get('quality_metric'))} |"
            )

    lines.append("")
    winner_specs = [
        ("tokens/s", "tokens_per_s", "max"),
        ("peak_gpu_mem_mb", "peak_gpu_mem_mb", "min"),
        ("quality_metric", "quality_metric", "max"),
    ]

    for label, key, mode in winner_specs:
        winner = _winner_by_metric(rows, key, mode)
        if winner is None:
            lines.append(f"Winner ({label}, {mode}): n/a")
        else:
            variant, value = winner
            lines.append(f"Winner ({label}, {mode}): `{variant}` ({value:.3f})")
    lines.append("")
    return "\n".join(lines)


def _parse_variants(cfg: dict[str, Any]) -> list[dict[str, Any]]:
    variants = cfg.get("compare_variants", [])
    if not variants:
        return [
            {
                "name": "configured",
                "cache_type_k": str(cfg.get("cache_type_k", "turbo3")),
                "cache_type_v": str(cfg.get("cache_type_v", "turbo3")),
            }
        ]

    if not isinstance(variants, list):
        raise ValueError("compare_variants must be a list")

    out: list[dict[str, Any]] = []
    for i, item in enumerate(variants):
        if not isinstance(item, dict):
            raise ValueError(f"compare_variants[{i}] must be an object")
        name = str(item.get("name", f"variant_{i}"))
        ctk = str(item.get("cache_type_k", cfg.get("cache_type_k", "turbo3")))
        ctv = str(item.get("cache_type_v", cfg.get("cache_type_v", "turbo3")))
        out.append({"name": name, "cache_type_k": ctk, "cache_type_v": ctv})
    return out


def _run_once(cmd: list[str]) -> tuple[int, str, str]:
    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        check=False,
    )
    return proc.returncode, proc.stdout, proc.stderr


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        default="configs/llamacpp_mvp_phase1.json",
        help="Path to JSON config",
    )
    parser.add_argument(
        "--output-dir",
        default="reports/llamacpp_mvp",
        help="Directory for raw and parsed results",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        default=False,
        help="Only print command and write command manifest",
    )
    parser.add_argument(
        "--compare",
        action="store_true",
        default=False,
        help="Run all compare_variants from config and emit combined summary",
    )
    parser.add_argument(
        "--precheck-only",
        action="store_true",
        default=False,
        help="Run only environment precheck and exit",
    )
    parser.add_argument(
        "--require-real-turbo",
        action="store_true",
        default=False,
        help="Fail the run if turbo3/turbo4 resolves via proxy aliases instead of real backend types",
    )
    parser.add_argument(
        "--emit-compare-md",
        action="store_true",
        default=False,
        help="Emit markdown comparison table from summary rows after run completion.",
    )
    parser.add_argument(
        "--compare-md-path",
        default="",
        help="Optional explicit output path for markdown compare report.",
    )
    args = parser.parse_args()

    cfg_path = _resolve_repo_path(args.config)
    cfg = _read_json(cfg_path)

    out_dir = _resolve_repo_path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    run_id = _timestamp()

    precheck = _precheck(cfg)
    precheck_path = out_dir / f"{run_id}-precheck.json"
    precheck_path.write_text(json.dumps(precheck, indent=2), encoding="utf-8")

    print(f"Precheck: {precheck_path}")
    if precheck["warnings"]:
        print("Precheck warnings:")
        for warning in precheck["warnings"]:
            print(f"- {warning}")

    if args.precheck_only:
        print("Precheck-only mode; exiting.")
        return

    if not args.dry_run and not precheck["ok"]:
        print("Precheck errors:")
        for error in precheck["errors"]:
            print(f"- {error}")
        raise SystemExit(2)

    variants = _parse_variants(cfg) if args.compare else _parse_variants({})
    if not args.compare:
        variants = [
            {
                "name": "configured",
                "cache_type_k": str(cfg.get("cache_type_k", "turbo3")),
                "cache_type_v": str(cfg.get("cache_type_v", "turbo3")),
            }
        ]

    summary_rows: list[dict[str, Any]] = []
    strict_violations: list[dict[str, Any]] = []

    for idx, variant in enumerate(variants):
        run_cfg = dict(cfg)
        run_cfg["cache_type_k"] = variant["cache_type_k"]
        run_cfg["cache_type_v"] = variant["cache_type_v"]
        cmd = _build_command(run_cfg, require_real_turbo=bool(args.require_real_turbo))

        manifest = {
            "run_id": run_id,
            "variant": variant,
            "config_path": str(cfg_path),
            "command": cmd,
            "command_shell": " ".join(shlex.quote(x) for x in cmd),
            "dry_run": bool(args.dry_run),
        }

        manifest_path = out_dir / f"{run_id}-v{idx}-{variant['name']}-manifest.json"
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

        print("Prepared command:")
        print(manifest["command_shell"])
        print(f"Manifest: {manifest_path}")

        if args.dry_run:
            quality_payload = _compute_quality_metric(run_cfg, variant)
            summary_rows.append(
                {
                    "variant": variant["name"],
                    "cache_type_k": variant["cache_type_k"],
                    "cache_type_v": variant["cache_type_v"],
                    "effective_cache_type_k": None,
                    "effective_cache_type_v": None,
                    "proxy_aliases": {},
                    "return_code": None,
                    "sample_count": 0,
                    "tokens_per_s": None,
                    "peak_gpu_mem_mb": None,
                    "peak_gpu_mem_source": "dry-run",
                    "mean_of_means": None,
                    **quality_payload,
                    "parsed_path": None,
                    "raw_path": None,
                }
            )
            continue

        return_code, stdout, stderr = _run_once(cmd)
        raw_path = out_dir / f"{run_id}-v{idx}-{variant['name']}-raw.txt"
        raw_path.write_text(stdout + "\n\n[stderr]\n" + stderr, encoding="utf-8")

        proxy_aliases = _detect_proxy_aliases(stderr)
        turbo_telemetry = _parse_turbo_telemetry(stderr)
        effective_k = proxy_aliases.get(str(variant["cache_type_k"]).lower(), str(variant["cache_type_k"]).lower())
        effective_v = proxy_aliases.get(str(variant["cache_type_v"]).lower(), str(variant["cache_type_v"]).lower())

        # Override effective types from telemetry if available (more precise).
        req_k = str(variant["cache_type_k"]).lower()
        req_v = str(variant["cache_type_v"]).lower()
        if req_k in turbo_telemetry:
            effective_k = turbo_telemetry[req_k].get("effective", effective_k)
        if req_v in turbo_telemetry:
            effective_v = turbo_telemetry[req_v].get("effective", effective_v)

        # Strict gate: check both legacy proxy aliases AND telemetry mismatch.
        telemetry_mismatch = False
        if turbo_telemetry and _uses_turbo_alias(variant):
            for req_type in [req_k, req_v]:
                if req_type in turbo_telemetry:
                    tel = turbo_telemetry[req_type]
                    if tel.get("effective") != tel.get("requested"):
                        telemetry_mismatch = True
                    if tel.get("mode") == "proxy":
                        telemetry_mismatch = True

        if args.require_real_turbo and _uses_turbo_alias(variant) and (
            proxy_aliases or return_code != 0 or telemetry_mismatch
        ):
            reason = "legacy proxy alias detected"
            if telemetry_mismatch:
                reason = "telemetry shows effective type != requested type (proxy/alias mode)"
            elif not proxy_aliases and return_code != 0:
                reason = "turbo type rejected by strict backend gate"

            strict_violations.append(
                {
                    "variant": variant["name"],
                    "cache_type_k": variant["cache_type_k"],
                    "cache_type_v": variant["cache_type_v"],
                    "effective_cache_type_k": effective_k,
                    "effective_cache_type_v": effective_v,
                    "proxy_aliases": proxy_aliases,
                    "turbo_telemetry": turbo_telemetry,
                    "reason": reason,
                    "return_code": return_code,
                }
            )

        parsed = _parse_bench_output(stdout)
        values = [sample["value"] for sample in parsed["samples"]]
        mean_of_means = float(sum(values) / len(values)) if values else None
        tokens_per_s = _extract_tokens_per_s(parsed)
        peak_gpu_mem_mb, peak_gpu_mem_source = _sample_peak_gpu_mem_mb(run_cfg, stdout, stderr)
        quality_payload = _compute_quality_metric(run_cfg, variant)

        parsed.update(
            {
                "run_id": run_id,
                "variant": variant,
                "return_code": return_code,
                "proxy_aliases": proxy_aliases,
                "turbo_telemetry": turbo_telemetry,
                "effective_cache_type_k": effective_k,
                "effective_cache_type_v": effective_v,
                "tokens_per_s": tokens_per_s,
                "peak_gpu_mem_mb": peak_gpu_mem_mb,
                "peak_gpu_mem_source": peak_gpu_mem_source,
                **quality_payload,
                "raw_path": str(raw_path),
                "manifest_path": str(manifest_path),
                "mean_of_means": mean_of_means,
            }
        )

        parsed_path = out_dir / f"{run_id}-v{idx}-{variant['name']}-parsed.json"
        parsed_path.write_text(json.dumps(parsed, indent=2), encoding="utf-8")

        print(f"Return code: {return_code}")
        print(f"Raw output:  {raw_path}")
        print(f"Parsed JSON: {parsed_path}")

        summary_rows.append(
            {
                "variant": variant["name"],
                "cache_type_k": variant["cache_type_k"],
                "cache_type_v": variant["cache_type_v"],
                "effective_cache_type_k": effective_k,
                "effective_cache_type_v": effective_v,
                "proxy_aliases": proxy_aliases,
                "turbo_telemetry": turbo_telemetry,
                "return_code": return_code,
                "sample_count": parsed["sample_count"],
                "tokens_per_s": tokens_per_s,
                "peak_gpu_mem_mb": peak_gpu_mem_mb,
                "peak_gpu_mem_source": peak_gpu_mem_source,
                "mean_of_means": mean_of_means,
                **quality_payload,
                "parsed_path": str(parsed_path),
                "raw_path": str(raw_path),
            }
        )

    summary = {
        "run_id": run_id,
        "compare_mode": bool(args.compare),
        "dry_run": bool(args.dry_run),
        "require_real_turbo": bool(args.require_real_turbo),
        "metrics_schema_version": 1,
        "comparison_axes": ["tokens_per_s", "peak_gpu_mem_mb", "quality_metric"],
        "strict_violations": strict_violations,
        "precheck_path": str(precheck_path),
        "rows": summary_rows,
    }

    paper_proof_reasons = _compute_paper_proof_incomplete_reasons(summary_rows, strict_violations)
    summary["paper_proof_incomplete"] = len(paper_proof_reasons) > 0
    summary["paper_proof_incomplete_reasons"] = paper_proof_reasons

    stage, remaining_steps = _compute_remaining_steps(strict_violations, precheck)
    summary["implementation_stage"] = stage
    summary["remaining_steps_to_real_turbo"] = remaining_steps
    summary["real_turbo_steps"] = REAL_TURBO_STEPS

    summary_path = out_dir / f"{run_id}-summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Summary JSON: {summary_path}")

    if args.emit_compare_md:
        markdown = _build_compare_markdown(summary, summary_path)
        if args.compare_md_path:
            compare_md_path = _resolve_repo_path(args.compare_md_path)
        else:
            compare_md_path = out_dir / f"{run_id}-compare.md"
        compare_md_path.parent.mkdir(parents=True, exist_ok=True)
        compare_md_path.write_text(markdown, encoding="utf-8")
        print(f"Compare markdown: {compare_md_path}")

    if summary_rows and all(row["mean_of_means"] is not None for row in summary_rows):
        ranked = sorted(summary_rows, key=lambda row: float(row["mean_of_means"]), reverse=True)
        print("Ranked by mean_of_means (higher is better):")
        for row in ranked:
            proxy_note = ""
            if row.get("proxy_aliases"):
                proxy_note = (
                    f" [effective k={row.get('effective_cache_type_k')}, "
                    f"v={row.get('effective_cache_type_v')}; proxy]"
                )
            print(
                f"- {row['variant']}: {row['mean_of_means']:.3f} "
                f"(k={row['cache_type_k']}, v={row['cache_type_v']}){proxy_note}"
            )

    if strict_violations:
        print("Strict real-turbo mode violations:")
        for violation in strict_violations:
            print(
                f"- {violation['variant']}: requested ({violation['cache_type_k']}, {violation['cache_type_v']}) "
                f"resolved to ({violation['effective_cache_type_k']}, {violation['effective_cache_type_v']})"
            )
        if summary.get("paper_proof_incomplete"):
            reasons = "; ".join(summary.get("paper_proof_incomplete_reasons", []))
            print(f"paper-proof incomplete: {reasons}")
        print(f"Remaining steps to real TurboQuant completion: {remaining_steps}")
        raise SystemExit(3)

    print(f"Implementation stage: {stage}")
    print(f"Remaining steps to real TurboQuant completion: {remaining_steps}")


if __name__ == "__main__":
    main()
