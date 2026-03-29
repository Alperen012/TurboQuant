@echo off
setlocal enabledelayedexpansion

set MODEL=C:\Users\a1\Documents\myprojects\TurboQuant\data\TinyLlama.gguf
set BINARY=..\..\llama.cpp\build\bin\llama-completion.exe
set PROMPT=You are a helpful assistant. Write a detailed essay about the complete history of artificial intelligence from the 1950s to today covering key milestones and breakthroughs.
set CONTEXT=4096
set TOKENS=100
set NGL=999
set TMPDIR=%~dp0..\tmp_bench

if not exist "%TMPDIR%" mkdir "%TMPDIR%"

echo ============================================================
echo   TurboQuant KV-Cache Performance Benchmark
echo ============================================================
echo   Model   : TinyLlama.gguf
echo   Context : %CONTEXT% tokens
echo   Gen     : %TOKENS% tokens
echo   GPU     : All layers (%NGL%)
echo ============================================================

echo.
echo --- [TEST 1/3] f16 (Baseline - No compression) ---
echo   Running...
"%BINARY%" -m "%MODEL%" -p "%PROMPT%" -n %TOKENS% -ngl %NGL% -c %CONTEXT% -ctk f16 -ctv f16 -fa 1 > "%TMPDIR%\f16.txt" 2>&1
echo   Done.
findstr /C:"CUDA0" "%TMPDIR%\f16.txt"
echo.

echo --- [TEST 2/3] turbo4 (4-bit compressed KV cache) ---
echo   Running...
"%BINARY%" -m "%MODEL%" -p "%PROMPT%" -n %TOKENS% -ngl %NGL% -c %CONTEXT% -ctk turbo4 -ctv turbo4 -fa 1 > "%TMPDIR%\turbo4.txt" 2>&1
echo   Done.
findstr /C:"CUDA0" "%TMPDIR%\turbo4.txt"
echo.

echo --- [TEST 3/3] turbo3 (3-bit compressed KV cache) ---
echo   Running...
"%BINARY%" -m "%MODEL%" -p "%PROMPT%" -n %TOKENS% -ngl %NGL% -c %CONTEXT% -ctk turbo3 -ctv turbo3 -fa 1 > "%TMPDIR%\turbo3.txt" 2>&1
echo   Done.
findstr /C:"CUDA0" "%TMPDIR%\turbo3.txt"
echo.

echo ============================================================
echo   SUMMARY - Side by Side
echo ============================================================
echo.
echo   f16  (Baseline):
findstr /C:"CUDA0" "%TMPDIR%\f16.txt"
echo.
echo   turbo4 (4-bit):
findstr /C:"CUDA0" "%TMPDIR%\turbo4.txt"
echo.
echo   turbo3 (3-bit):
findstr /C:"CUDA0" "%TMPDIR%\turbo3.txt"
echo.
echo ============================================================
echo   Benchmark Complete!
echo ============================================================
