import argparse
import subprocess
import sys
import re
from pathlib import Path

def parse_ppl_output(stdout: str) -> float:
    # Look for "Final estimate: PPL = x.xxxx"
    match = re.search(r"Final estimate:\s*PPL\s*=\s*([0-9.]+)", stdout)
    if match:
        return float(match.group(1))
    return float('inf')

def run_ppl(exe_path: Path, model: Path, dataset: Path, ctx: int, ctk: str, ctv: str) -> float:
    cmd = [
        str(exe_path),
        "-m", str(model),
        "-f", str(dataset),
        "-c", str(ctx),
        "-ctk", ctk,
        "-ctv", ctv,
        "--log-disable" # Suppress verbose llama.cpp logs to keep it clean, but retain stderr if needed
    ]
    
    print(f"Running: {' '.join(cmd)}")
    
    try:
        # PPL is typically printed to stdout, but we capture both
        result = subprocess.run(cmd, capture_output=True, text=True, check=True)
        ppl = parse_ppl_output(result.stdout + result.stderr)
        return ppl
    except subprocess.CalledProcessError as e:
        print(f"Error running llama-perplexity: {e}")
        print(f"Stdout: {e.stdout}")
        print(f"Stderr: {e.stderr}")
        return float('inf')

def main():
    parser = argparse.ArgumentParser(description="TurboQuant PPL Benchmark Harness")
    parser.add_argument("--exe", type=str, required=True, help="Path to llama-perplexity executable")
    parser.add_argument("--model", type=str, required=True, help="Path to GGUF model")
    parser.add_argument("--dataset", type=str, required=True, help="Path to dataset file (e.g. wikitext-2-raw/wiki.test.raw)")
    parser.add_argument("--ctx", type=int, default=4096, help="Context size")
    
    args = parser.parse_args()
    
    exe_path = Path(args.exe)
    if not exe_path.exists():
        print(f"Executable not found: {exe_path}")
        sys.exit(1)
        
    model_path = Path(args.model)
    if not model_path.exists():
        print(f"Model not found: {model_path}")
        sys.exit(1)
        
    dataset_path = Path(args.dataset)
    if not dataset_path.exists():
        print(f"Dataset not found: {dataset_path}")
        sys.exit(1)

    configs = [
        ("f16", "f16"),
        ("q8_0", "q8_0"),
        ("turbo4", "turbo4"),
        ("turbo3", "turbo3"),
    ]
    
    results = {}
    
    print(f"=== TurboQuant PPL Benchmark ===")
    print(f"Model: {model_path.name}")
    print(f"Dataset: {dataset_path.name}")
    print(f"Context: {args.ctx}\n")
    
    for ctk, ctv in configs:
        print(f"Evaluating K={ctk}, V={ctv} ...")
        ppl = run_ppl(exe_path, model_path, dataset_path, args.ctx, ctk, ctv)
        results[(ctk, ctv)] = ppl
        print(f"Result -> PPL: {ppl:.4f}\n")
        
    print("\n=== Summary ===")
    print(f"{'K-Cache':<10} | {'V-Cache':<10} | {'Perplexity':<10} | {'Degradation vs f16':<15}")
    print("-" * 55)
    
    base_ppl = results.get(("f16", "f16"), float('inf'))
    
    for (ctk, ctv), ppl in results.items():
        if base_ppl != float('inf') and base_ppl > 0:
            deg = ((ppl - base_ppl) / base_ppl) * 100
            deg_str = f"+{deg:.2f}%"
        else:
            deg_str = "N/A"
            
        print(f"{ctk:<10} | {ctv:<10} | {ppl:<10.4f} | {deg_str:<15}")

if __name__ == "__main__":
    main()
