import subprocess
import os

model_path = r"C:\Users\a1\Documents\myprojects\TurboQuant\data\TinyLlama.gguf"
binary_path = r"..\..\llama.cpp\build\bin\llama-cli.exe"

def run_test(name, ctk, ctv):
    print(f"--- [TEST] {name} ---")
    cmd = [
        binary_path,
        "-m", model_path,
        "-p", "You are a helpful assistant. Write a short essay.",
        "-n", "50",
        "-ngl", "999",
        "-c", "4096",
        "-ctk", ctk,
        "-ctv", ctv,
        "-fa", "1"
    ]
    
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding='utf-8', errors='replace')
    out, _ = proc.communicate(input="/exit\n")
    
    for line in out.splitlines():
        if "CUDA0" in line:
            print(line.strip())
    print("Done.\n")

run_test("f16", "f16", "f16")
run_test("turbo4", "turbo4", "turbo4")
run_test("turbo3", "turbo3", "turbo3")

