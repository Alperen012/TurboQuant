"""Generate a markdown comparison report from llama.cpp MVP summary JSON."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[1]


def _resolve_repo_path(path_like: str) -> Path:
    path = Path(path_like)
    if path.is_absolute():
        return path
    return REPO_ROOT / path


def _find_latest_summary(summary_dir: Path) -> Path:
    candidates = sorted(summary_dir.glob("*-summary.json"))
    if not candidates:
        raise FileNotFoundError(f"no summary json found under: {summary_dir}")
    return candidates[-1]


def _format_value(value: Any, decimals: int = 3) -> str:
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


def _build_markdown(summary: dict[str, Any], summary_path: Path) -> str:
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

    impl_mode = summary.get("turbo_implementation_mode")
    if impl_mode:
        lines.append(f"Turbo implementation mode: `{impl_mode}`")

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
                f"{_format_value(row.get('tokens_per_s'))} | "
                f"{_format_value(row.get('peak_gpu_mem_mb'))} | "
                f"{_format_value(row.get('quality_metric'))} |"
            )
        else:
            lines.append(
                "| "
                f"{row.get('variant', 'unknown')} | "
                f"{_format_value(row.get('tokens_per_s'))} | "
                f"{_format_value(row.get('peak_gpu_mem_mb'))} | "
                f"{_format_value(row.get('quality_metric'))} |"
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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--summary-json",
        default="",
        help="Path to a specific *-summary.json file. If omitted, latest file in --summary-dir is used.",
    )
    parser.add_argument(
        "--summary-dir",
        default="reports/llamacpp_mvp",
        help="Directory containing runner summary outputs.",
    )
    parser.add_argument(
        "--output-md",
        default="",
        help="Output markdown path. Defaults to <summary-stem>-compare.md next to summary JSON.",
    )
    args = parser.parse_args()

    if args.summary_json:
        summary_path = _resolve_repo_path(args.summary_json)
    else:
        summary_dir = _resolve_repo_path(args.summary_dir)
        summary_path = _find_latest_summary(summary_dir)

    if not summary_path.exists():
        raise FileNotFoundError(f"summary json does not exist: {summary_path}")

    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    markdown = _build_markdown(summary, summary_path)

    if args.output_md:
        output_md = _resolve_repo_path(args.output_md)
    else:
        stem = summary_path.name.replace("-summary.json", "")
        output_md = summary_path.parent / f"{stem}-compare.md"

    output_md.parent.mkdir(parents=True, exist_ok=True)
    output_md.write_text(markdown, encoding="utf-8")

    print(f"summary: {summary_path}")
    print(f"report:  {output_md}")


if __name__ == "__main__":
    main()
