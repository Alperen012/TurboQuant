import argparse
import subprocess
import sys
import re
from pathlib import Path

def run_passkey(exe_path: Path, model: Path, ctx: int, ctk: str, ctv: str) -> bool:
    cmd = [
        str(exe_path),
        "-m", str(model),
        "-c", str(ctx),
        "-ctk", ctk,
        "-ctv", ctv,
        "--log-disable"
    ]
    
    print(f"Running passkey test at context {ctx} with K={ctk}, V={ctv}...")
    
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, check=True)
        out = result.stdout + result.stderr
        # llama-passkey usually prints "passkey match: 1"
        if "passkey match: 1" in out:
            return True
        elif "passkey match: 0" in out:
            return False
            
        # fallback string matching:
        match = re.search(r"passkey match:\s*([01])", out)
        if match:
            return match.group(1) == "1"
            
        print("Warning: Could not parse passkey match result:")
        print(out)
        return False
        
    except subprocess.CalledProcessError as e:
        print(f"Error running llama-passkey: {e}")
        return False

def main():
    parser = argparse.ArgumentParser(description="TurboQuant Long Context Retrieval (NIAH) Harness")
    parser.add_argument("--exe", type=str, required=True, help="Path to llama-passkey executable")
    parser.add_argument("--model", type=str, required=True, help="Path to GGUF model")
    parser.add_argument("--max_ctx", type=int, default=32768, help="Maximum context size to test")
    
    args = parser.parse_args()
    
    exe_path = Path(args.exe)
    if not exe_path.exists():
        print(f"Executable not found: {exe_path}")
        sys.exit(1)
        
    model_path = Path(args.model)
    if not model_path.exists():
        print(f"Model not found: {model_path}")
        sys.exit(1)

    configs = [
        ("f16", "f16"),
        ("turbo4", "turbo4"),
        ("turbo3", "turbo3"),
    ]
    
    depths = [4096, 8192, 16384, args.max_ctx]
    
    results = {cfg: {} for cfg in configs}
    
    print(f"=== TurboQuant Context Retrieval (NIAH) Benchmark ===")
    print(f"Model: {model_path.name}")
    print(f"Max Context: {args.max_ctx}\n")
    
    for ctx in depths:
        if ctx > args.max_ctx:
            continue
            
        for ctk, ctv in configs:
            success = run_passkey(exe_path, model_path, ctx, ctk, ctv)
            results[(ctk, ctv)][ctx] = success
            status = "PASS" if success else "FAIL"
            print(f"[{ctx} tokens] K={ctk:<6} V={ctv:<6} -> {status}")
            
    print("\n=== Summary (Pass/Fail) ===")
    header = f"{'Config (K/V)':<15} | " + " | ".join(f"{d:<6}" for d in depths if d <= args.max_ctx)
    print(header)
    print("-" * len(header))
    
    for (ctk, ctv), depth_results in results.items():
        name = f"{ctk}/{ctv}"
        row = f"{name:<15} | " + " | ".join(f"{('PASS' if depth_results.get(d, False) else 'FAIL'):<6}" for d in depths if d <= args.max_ctx)
        print(row)

if __name__ == "__main__":
    main()
