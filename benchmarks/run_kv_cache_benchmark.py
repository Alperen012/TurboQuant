#!/usr/bin/env python3
"""
TurboQuant KV-Cache Benchmark Suite
====================================
Runs llama-cli with different KV-cache quantization types (f16, q8_0, turbo3, turbo4)
and produces a side-by-side performance comparison report.

Usage:
    python benchmarks/run_kv_cache_benchmark.py                     # auto-detect model & binary
    python benchmarks/run_kv_cache_benchmark.py --model PATH        # explicit model
    python benchmarks/run_kv_cache_benchmark.py --types f16,q8_0    # only compare specific types
    python benchmarks/run_kv_cache_benchmark.py --context 8192      # larger context window
    python benchmarks/run_kv_cache_benchmark.py --output report.md  # save markdown report
"""

import argparse
import glob
import json
import os
import platform
import re
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

# ──────────────────────────────────────────────────────────────────────────────
# Configuration
# ──────────────────────────────────────────────────────────────────────────────

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent

# Default binary paths (relative to project root)
DEFAULT_BINARY_PATHS = [
    PROJECT_ROOT / ".." / "llama.cpp" / "build" / "bin" / "llama-cli.exe",
    PROJECT_ROOT / ".." / "llama.cpp" / "build" / "bin" / "llama-cli",
    PROJECT_ROOT / "build" / "bin" / "llama-cli.exe",
    PROJECT_ROOT / "build" / "bin" / "llama-cli",
]

# Default model search paths
DEFAULT_MODEL_GLOBS = [
    str(Path.home() / ".cache" / "huggingface" / "hub" / "**" / "*.gguf"),
    str(PROJECT_ROOT / "models" / "*.gguf"),
]

# KV cache type metadata
KV_TYPE_INFO = {
    "f16":    {"bits": 16, "label": "FP16 (Baseline)",        "color": "\033[37m"},
    "q8_0":   {"bits": 8,  "label": "Q8_0 (8-bit)",           "color": "\033[36m"},
    "q4_0":   {"bits": 4,  "label": "Q4_0 (4-bit)",           "color": "\033[33m"},
    "turbo4": {"bits": 4,  "label": "TurboQuant-4 (4-bit)",   "color": "\033[35m"},
    "turbo3": {"bits": 3,  "label": "TurboQuant-3 (3-bit)",   "color": "\033[31m"},
}

RESET = "\033[0m"
BOLD  = "\033[1m"
GREEN = "\033[32m"
RED   = "\033[31m"
CYAN  = "\033[36m"
YELLOW = "\033[33m"
DIM   = "\033[2m"

# Benchmark prompt
BENCHMARK_PROMPT = (
    "You are a helpful assistant. Write a detailed essay about the complete history "
    "of artificial intelligence, covering its origins in the 1950s with Alan Turing "
    "and the Dartmouth Conference, the symbolic AI era, expert systems, the AI winters, "
    "the rise of machine learning and deep learning, and modern large language models."
)


# ──────────────────────────────────────────────────────────────────────────────
# Utility Functions
# ──────────────────────────────────────────────────────────────────────────────

def find_binary():
    """Auto-detect the llama-cli binary."""
    for path in DEFAULT_BINARY_PATHS:
        if path.exists():
            return str(path)
    exe = "llama-cli.exe" if platform.system() == "Windows" else "llama-cli"
    for p in os.environ.get("PATH", "").split(os.pathsep):
        candidate = Path(p) / exe
        if candidate.exists():
            return str(candidate)
    return None


def find_model():
    """Auto-detect a GGUF model file."""
    for pattern in DEFAULT_MODEL_GLOBS:
        matches = glob.glob(pattern, recursive=True)
        if matches:
            matches.sort(key=lambda f: os.path.getsize(f), reverse=True)
            return matches[0]
    return None


def format_speed(val):
    if val is None:
        return f"{RED}FAILED{RESET}"
    if val >= 500:
        return f"{GREEN}{BOLD}{val:>8.1f}{RESET}"
    elif val >= 100:
        return f"{GREEN}{val:>8.1f}{RESET}"
    elif val >= 50:
        return f"{CYAN}{val:>8.1f}{RESET}"
    else:
        return f"{YELLOW}{val:>8.1f}{RESET}"


def format_improvement(baseline, current):
    if baseline is None or current is None or baseline == 0:
        return "N/A"
    pct = ((current - baseline) / baseline) * 100
    if pct > 0:
        return f"{GREEN}+{pct:.1f}%{RESET}"
    elif pct < 0:
        return f"{RED}{pct:.1f}%{RESET}"
    else:
        return "0.0%"


def parse_speeds(output_text):
    """Parse prompt and generation speeds from llama-cli output."""
    prompt_speed = None
    gen_speed = None

    # Format: [ Prompt: 599.7 t/s | Generation: 92.9 t/s ]
    match = re.search(r"Prompt:\s*([\d.]+)\s*t/s.*?Generation:\s*([\d.]+)\s*t/s", output_text)
    if match:
        prompt_speed = float(match.group(1))
        gen_speed = float(match.group(2))
        return prompt_speed, gen_speed

    # Fallback: parse timings lines
    pp_match = re.search(r"prompt eval.*?([\d.]+)\s*tokens per second", output_text)
    tg_match = re.search(r"eval.*?([\d.]+)\s*tokens per second", output_text)
    if pp_match:
        prompt_speed = float(pp_match.group(1))
    if tg_match:
        gen_speed = float(tg_match.group(1))

    return prompt_speed, gen_speed


def estimate_kv_vram_mb(context_size, num_layers, head_dim, num_kv_heads, bits):
    """Estimate KV cache VRAM usage in MB (theoretical)."""
    if bits is None or bits == "?":
        return 0.0
    bytes_total = 2 * num_layers * context_size * num_kv_heads * head_dim * (float(bits) / 8.0)
    return bytes_total / (1024 * 1024)


def get_gpu_vram_usage_mb(device_index=0):
    """Query nvidia-smi for current GPU memory usage in MiB. Returns None if unavailable."""
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits",
             f"--id={device_index}"],
            capture_output=True, text=True, timeout=5,
        )
        if result.returncode == 0 and result.stdout.strip():
            return float(result.stdout.strip().split("\n")[0])
    except Exception:
        pass
    return None


def get_gpu_total_vram_mb(device_index=0):
    """Query nvidia-smi for total GPU memory in MiB."""
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits",
             f"--id={device_index}"],
            capture_output=True, text=True, timeout=5,
        )
        if result.returncode == 0 and result.stdout.strip():
            return float(result.stdout.strip().split("\n")[0])
    except Exception:
        pass
    return None


# ──────────────────────────────────────────────────────────────────────────────
# GPU Monitoring (nvidia-smi based)
# ──────────────────────────────────────────────────────────────────────────────

class GpuMonitor:
    """Manages an external nvidia-smi process to track VRAM usage over time."""

    def __init__(self, device_index=0):
        self._device_index = device_index
        self._proc = None
        self._log_file = Path("vram_monitor.csv")
        self._baseline_vram = None

    def start(self):
        """Start the background monitor."""
        self._baseline_vram = get_gpu_vram_usage_mb(self._device_index)
        try:
            # Query memory.used every 100ms
            # Note: Using -f for direct logging to file
            self._proc = subprocess.Popen(
                [
                    "nvidia-smi",
                    "--query-gpu=memory.used",
                    "--format=csv,noheader,nounits",
                    f"--id={self._device_index}",
                    "-lms", "100",
                    "-f", str(self._log_file),
                ],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        except Exception:
            self._proc = None

    def stop(self):
        """Stop the monitor and return (baseline, peak, delta)."""
        peak_vram = self._baseline_vram or 0
        if self._proc:
            self._proc.terminate()
            try:
                self._proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self._proc.kill()

            if self._log_file.exists():
                try:
                    with open(self._log_file, "r") as f:
                        lines = f.readlines()
                        # Some lines might have headers or be empty if nvidia-smi just started
                        numeric_values = []
                        for line in lines:
                            clean = line.strip()
                            if clean and clean.replace('.', '', 1).isdigit():
                                numeric_values.append(float(clean))
                        
                        if numeric_values:
                            peak_vram = max(numeric_values)
                    self._log_file.unlink() # Cleanup file
                except Exception:
                    pass

        delta = (peak_vram - self._baseline_vram) if (self._baseline_vram is not None) else None
        return self._baseline_vram, peak_vram, delta


# ──────────────────────────────────────────────────────────────────────────────
# Benchmark Runner
# ──────────────────────────────────────────────────────────────────────────────

def run_single_benchmark(binary, model, kv_type, context, n_tokens, n_gpu_layers, flash_attn):
    """Run a single benchmark configuration and return parsed results."""
    cmd = [
        binary,
        "-m", model,
        "-p", BENCHMARK_PROMPT,
        "-n", str(n_tokens),
        "-ngl", str(n_gpu_layers),
        "-c", str(context),
        "-ctk", kv_type,
        "-ctv", kv_type,
        "--log-disable", # Keep output minimal for stability
    ]
    if flash_attn:
        cmd.extend(["-fa", "1"])

    # Add --single-turn so llama-cli exits after one generation pass
    cmd.extend(["--single-turn"])

    result = {
        "kv_type": kv_type,
        "context": context,
        "n_tokens": n_tokens,
        "prompt_speed": None,
        "gen_speed": None,
        "vram_baseline_mb": None,
        "vram_peak_mb": None,
        "vram_delta_mb": None,
        "success": False,
        "error": None,
    }

    monitor = GpuMonitor()
    try:
        monitor.start()

        # Run llama-cli
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            stdin=subprocess.DEVNULL,
        )

        stdout_bytes, stderr_bytes = proc.communicate(timeout=300) # Use communicate to drain pipes

        baseline, peak, delta = monitor.stop()
        result["vram_baseline_mb"] = baseline
        result["vram_peak_mb"] = peak
        result["vram_delta_mb"] = delta

        stdout = stdout_bytes.decode("utf-8", errors="replace")
        stderr = stderr_bytes.decode("utf-8", errors="replace")
        combined = stdout + "\n" + stderr
        prompt_speed, gen_speed = parse_speeds(combined)

        result["prompt_speed"] = prompt_speed
        result["gen_speed"] = gen_speed
        result["success"] = prompt_speed is not None and gen_speed is not None

        if not result["success"]:
            result["error"] = combined[-500:].strip() if combined.strip() else "No output"

    except subprocess.TimeoutExpired:
        monitor.stop()
        result["error"] = "Inference timed out after 300s"
    except FileNotFoundError:
        monitor.stop()
        result["error"] = f"Binary not found: {binary}"
    except Exception as e:
        monitor.stop()
        result["error"] = str(e)

    return result


def run_benchmark_suite(binary, model, kv_types, context, n_tokens, n_gpu_layers,
                        flash_attn, n_runs):
    """Run the full benchmark suite across all KV types."""
    all_results = {}
    total_tests = len(kv_types) * n_runs
    current = 0

    for kv_type in kv_types:
        info = KV_TYPE_INFO.get(kv_type, {"label": kv_type, "color": "", "bits": "?"})
        runs = []

        for run_idx in range(1, n_runs + 1):
            current += 1
            progress = f"[{current}/{total_tests}]"
            print(f"\n  {DIM}{progress}{RESET} Running {info['color']}{BOLD}{info['label']}{RESET} "
                  f"(run {run_idx}/{n_runs})...", end="", flush=True)

            start = time.time()
            result = run_single_benchmark(
                binary, model, kv_type, context, n_tokens, n_gpu_layers, flash_attn
            )
            elapsed = time.time() - start

            if result["success"]:
                vram_str = ""
                if result.get("vram_delta_mb") is not None:
                    vram_str = f", VRAM: +{result['vram_delta_mb']:.0f} MiB"
                print(f" {GREEN}✓{RESET} {elapsed:.1f}s "
                      f"(PP: {result['prompt_speed']:.1f} t/s, TG: {result['gen_speed']:.1f} t/s{vram_str})")
                runs.append(result)
            else:
                print(f" {RED}✗{RESET} {result['error'][:80] if result.get('error') else 'Unknown'}")
                runs.append(result)

        # Average the successful runs
        successful = [r for r in runs if r["success"]]
        if successful:
            vram_deltas = [r["vram_delta_mb"] for r in successful if r.get("vram_delta_mb") is not None]
            avg = {
                "kv_type": kv_type,
                "prompt_speed": sum(r["prompt_speed"] for r in successful) / len(successful),
                "gen_speed": sum(r["gen_speed"] for r in successful) / len(successful),
                "vram_delta_mb": sum(vram_deltas) / len(vram_deltas) if vram_deltas else None,
                "vram_peak_mb": max((r.get("vram_peak_mb") or 0) for r in successful),
                "success": True,
                "n_runs": len(successful),
            }
        else:
            avg = {
                "kv_type": kv_type,
                "success": False,
                "error": runs[0]["error"] if runs else "No runs",
                "n_runs": 0,
            }

        all_results[kv_type] = avg

    return all_results


# ──────────────────────────────────────────────────────────────────────────────
# Report Generation
# ──────────────────────────────────────────────────────────────────────────────

def print_terminal_report(results, kv_types, context, n_tokens, model_name, n_gpu_layers):
    """Print a rich terminal report."""
    baseline = results.get("f16")

    print(f"\n{'═' * 80}")
    print(f"{BOLD}{CYAN}  TurboQuant KV-Cache Performance Benchmark{RESET}")
    print(f"{'═' * 80}")
    print(f"  Model      : {BOLD}{model_name}{RESET}")
    print(f"  Context    : {context} tokens")
    print(f"  Generated  : {n_tokens} tokens")
    print(f"  GPU Layers : {n_gpu_layers}")
    print(f"  Timestamp  : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"{'─' * 80}")

    # Table header
    print(f"\n  {'KV Type':<28} {'Bits':>5} {'Prompt (t/s)':>13} {'vs f16':>10} "
          f"{'Gen (t/s)':>11} {'vs f16':>10} {'VRAM (real)':>12} {'vs f16':>10}")
    print(f"  {'─' * 27} {'─' * 5} {'─' * 13} {'─' * 10} {'─' * 11} {'─' * 10} {'─' * 12} {'─' * 10}")

    baseline_vram = None
    if baseline and baseline.get("vram_delta_mb") is not None:
        baseline_vram = baseline["vram_delta_mb"]

    for kv_type in kv_types:
        r = results.get(kv_type)
        info = KV_TYPE_INFO.get(kv_type, {"label": kv_type, "bits": "?", "color": ""})

        if r is None or not r["success"]:
            error = r["error"][:30] if r and r.get("error") else "N/A"
            print(f"  {info['color']}{info['label']:<28}{RESET} {str(info['bits']):>5} "
                  f"   {RED}FAILED: {error}{RESET}")
            continue

        # Use real measured VRAM delta, fallback to estimate
        vram_val = r.get("vram_delta_mb")
        if vram_val is not None:
            vram_str = f"{vram_val:>8.0f} MiB"
        else:
            # Fallback to estimate if real measurement failed
            est = estimate_kv_vram_mb(context, 28, 128, 8, info.get("bits", 16))
            vram_str = f"~{est:>6.0f} MiB"

        pp_improvement = ""
        tg_improvement = ""
        vram_improvement = ""
        if baseline and baseline["success"] and kv_type != "f16":
            pp_improvement = format_improvement(baseline["prompt_speed"], r["prompt_speed"])
            tg_improvement = format_improvement(baseline["gen_speed"], r["gen_speed"])
            if baseline_vram and vram_val and baseline_vram > 0:
                vram_saving = ((baseline_vram - vram_val) / baseline_vram) * 100
                vram_improvement = f"{GREEN}-{vram_saving:.0f}%{RESET}"

        print(f"  {info['color']}{info['label']:<28}{RESET} "
              f"{str(info.get('bits', '?')):>5} "
              f"{format_speed(r['prompt_speed'])} t/s "
              f"{pp_improvement:>18} "
              f"{format_speed(r['gen_speed'])} t/s "
              f"{tg_improvement:>18} "
              f"{vram_str} "
              f"{vram_improvement:>18}")

    # Summary
    if baseline and baseline["success"]:
        print(f"\n{'─' * 80}")
        print(f"  {BOLD}Key Findings:{RESET}")
        for kv_type in kv_types:
            if kv_type == "f16":
                continue
            r = results.get(kv_type)
            info = KV_TYPE_INFO.get(kv_type, {"label": kv_type, "bits": "?"})
            if r and r["success"]:
                pp_speedup = r["prompt_speed"] / baseline["prompt_speed"]
                tg_speedup = r["gen_speed"] / baseline["gen_speed"]
                # Use real VRAM ratio if available, else theoretical
                vram_curr = r.get("vram_delta_mb")
                if baseline_vram and vram_curr and vram_curr > 0:
                    vram_ratio = baseline_vram / vram_curr
                    vram_label = "measured"
                else:
                    bits_val = info.get("bits", 16)
                    try:
                        vram_ratio = 16.0 / float(bits_val)
                    except (ValueError, TypeError, ZeroDivisionError):
                        vram_ratio = 1.0
                    vram_label = "theoretical"
                print(f"  {info['color']}●{RESET} {info['label']:30s} → "
                      f"Prompt {GREEN}{pp_speedup:.2f}x{RESET}, "
                      f"Gen {GREEN}{tg_speedup:.2f}x{RESET}, "
                      f"VRAM {GREEN}{vram_ratio:.1f}x smaller ({vram_label}){RESET}")

    print(f"{'═' * 80}\n")


def generate_markdown_report(results, kv_types, context, n_tokens, model_name,
                             n_gpu_layers, output_path):
    """Generate a markdown report file."""
    baseline = results.get("f16")
    lines = []

    lines.append("# TurboQuant KV-Cache Performance Report")
    lines.append("")
    lines.append(f"**Generated:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append("")
    lines.append("## Configuration")
    lines.append("")
    lines.append("| Parameter | Value |")
    lines.append("|-----------|-------|")
    lines.append(f"| Model | `{model_name}` |")
    lines.append(f"| Context Window | {context} tokens |")
    lines.append(f"| Tokens Generated | {n_tokens} |")
    lines.append(f"| GPU Layers | {n_gpu_layers} |")
    lines.append(f"| Platform | {platform.system()} {platform.machine()} |")
    lines.append("")
    lines.append("## Results")
    lines.append("")
    lines.append("| KV Type | Bits | Prompt (t/s) | vs f16 | Generation (t/s) | vs f16 | Est. VRAM |")
    lines.append("|---------|------|-------------|--------|-----------------|--------|-----------|")

    for kv_type in kv_types:
        r = results.get(kv_type)
        info = KV_TYPE_INFO.get(kv_type, {"label": kv_type, "bits": "?"})
        if r is None or not r["success"]:
            lines.append(f"| {info['label']} | {info.get('bits', '?')} | FAILED | — | FAILED | — | — |")
            continue
        
        # Use real VRAM if available
        vram_curr = r.get("vram_delta_mb")
        if vram_curr is not None:
            vram_display = f"{vram_curr:.1f} MB (real)"
        else:
            est_vram = estimate_kv_vram_mb(context, 28, 128, 8, info.get("bits", 16))
            vram_display = f"{est_vram:.1f} MB (est)"

        pp_imp = "baseline"
        tg_imp = "baseline"
        if baseline and baseline["success"] and kv_type != "f16":
            pp_pct = ((r["prompt_speed"] - baseline["prompt_speed"]) / baseline["prompt_speed"]) * 100
            tg_pct = ((r["gen_speed"] - baseline["gen_speed"]) / baseline["gen_speed"]) * 100
            pp_imp = f"+{pp_pct:.1f}%" if pp_pct > 0 else f"{pp_pct:.1f}%"
            tg_imp = f"+{tg_pct:.1f}%" if tg_pct > 0 else f"{tg_pct:.1f}%"
        
        lines.append(f"| {info['label']} | {info.get('bits', '?')} | {r['prompt_speed']:.1f} | "
                     f"{pp_imp} | {r['gen_speed']:.1f} | {tg_imp} | {vram_display} |")

    # Key findings
    lines.append("")
    lines.append("## Key Findings")
    lines.append("")
    if baseline and baseline["success"]:
        baseline_vram = baseline.get("vram_delta_mb")
        for kv_type in kv_types:
            if kv_type == "f16":
                continue
            r = results.get(kv_type)
            info = KV_TYPE_INFO.get(kv_type, {"label": kv_type, "bits": "?"})
            if r and r["success"]:
                pp_speedup = r["prompt_speed"] / baseline["prompt_speed"]
                tg_speedup = r["gen_speed"] / baseline["gen_speed"]
                
                # VRAM ratio
                vram_curr = r.get("vram_delta_mb")
                if baseline_vram and vram_curr and vram_curr > 0:
                    vram_ratio = baseline_vram / vram_curr
                    vram_label = "measured"
                else:
                    bits_val = info.get("bits", 16)
                    try:
                        vram_ratio = 16.0 / float(bits_val)
                    except (ValueError, TypeError, ZeroDivisionError):
                        vram_ratio = 1.0
                    vram_label = "theoretical"

                lines.append(f"- **{info['label']}**: "
                             f"Prompt **{pp_speedup:.2f}x** faster, "
                             f"Generation **{tg_speedup:.2f}x** faster, "
                             f"KV-cache VRAM **{vram_ratio:.1f}x** smaller ({vram_label})")

    lines.append("")
    lines.append("## How to Reproduce")
    lines.append("")
    lines.append("```bash")
    lines.append(f"python benchmarks/run_kv_cache_benchmark.py --context {context} --tokens {n_tokens}")
    lines.append("```")
    lines.append("")

    lines.append("## Raw Data")
    lines.append("")
    lines.append("```json")
    json_data = {kv: {k: v for k, v in r.items()} for kv, r in results.items() if r}
    lines.append(json.dumps(json_data, indent=2, default=str))
    lines.append("```")

    report_text = "\n".join(lines) + "\n"
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(report_text)
    return output_path


# ──────────────────────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="TurboQuant KV-Cache Benchmark Suite",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python benchmarks/run_kv_cache_benchmark.py
  python benchmarks/run_kv_cache_benchmark.py --types f16,q8_0,turbo3
  python benchmarks/run_kv_cache_benchmark.py --context 8192 --tokens 256
  python benchmarks/run_kv_cache_benchmark.py --runs 3 --output report.md
        """
    )
    parser.add_argument("--binary", type=str, default=None,
                        help="Path to llama-cli binary (auto-detected if not specified)")
    parser.add_argument("--model", "-m", type=str, default=None,
                        help="Path to GGUF model (auto-detected if not specified)")
    parser.add_argument("--types", type=str, default="f16,q8_0,q4_0",
                        help="Comma-separated KV cache types to benchmark (default: f16,q8_0,q4_0)")
    parser.add_argument("--context", "-c", type=int, default=4096,
                        help="Context window size (default: 4096)")
    parser.add_argument("--tokens", "-n", type=int, default=100,
                        help="Number of tokens to generate (default: 100)")
    parser.add_argument("--gpu-layers", "-ngl", type=int, default=999,
                        help="Number of GPU layers (default: 999 = all)")
    parser.add_argument("--no-flash-attn", action="store_true",
                        help="Disable flash attention (enabled by default)")
    parser.add_argument("--runs", type=int, default=1,
                        help="Number of runs per config for averaging (default: 1)")
    parser.add_argument("--output", "-o", type=str, default=None,
                        help="Save markdown report to this path")

    args = parser.parse_args()

    binary = args.binary or find_binary()
    if not binary or not Path(binary).exists():
        print(f"{RED}Error: Could not find llama-cli binary.{RESET}")
        sys.exit(1)

    model = args.model or find_model()
    if not model or not Path(model).exists():
        print(f"{RED}Error: Could not find a GGUF model.{RESET}")
        sys.exit(1)

    model_name = Path(model).name
    kv_types = [t.strip() for t in args.types.split(",")]
    flash_attn = not args.no_flash_attn

    print(f"\n{BOLD}{CYAN}╔══════════════════════════════════════════════════════════════════╗{RESET}")
    print(f"{BOLD}{CYAN}║        TurboQuant KV-Cache Performance Benchmark Suite          ║{RESET}")
    print(f"{BOLD}{CYAN}╚══════════════════════════════════════════════════════════════════╝{RESET}")
    print(f"\n  Binary       : {binary}")
    print(f"  Model        : {model_name}")
    print(f"  KV Types     : {', '.join(kv_types)}")
    print(f"  Context      : {args.context} tokens")
    print(f"  Generate     : {args.tokens} tokens")
    print(f"  GPU Layers   : {args.gpu_layers}")
    print(f"  Flash Attn   : {'Yes' if flash_attn else 'No'}")
    print(f"  Runs/Config  : {args.runs}")
    print(f"\n  {DIM}Starting benchmark...{RESET}")

    start_time = time.time()
    results = run_benchmark_suite(
        binary=binary, model=model, kv_types=kv_types,
        context=args.context, n_tokens=args.tokens,
        n_gpu_layers=args.gpu_layers, flash_attn=flash_attn,
        n_runs=args.runs,
    )
    total_time = time.time() - start_time

    print_terminal_report(results, kv_types, args.context, args.tokens,
                          model_name, args.gpu_layers)
    print(f"  {DIM}Total benchmark time: {total_time:.1f}s{RESET}\n")

    # Save report
    report_path = args.output or str(PROJECT_ROOT / "reports" / "kv_cache_benchmark.md")
    generate_markdown_report(
        results, kv_types, args.context, args.tokens,
        model_name, args.gpu_layers, report_path
    )
    print(f"  {GREEN}✓{RESET} Report saved to: {report_path}\n")


if __name__ == "__main__":
    main()
