@echo off
set "VCVARS_PATH=C:\Program Files\Microsoft Visual Studio\18\Insiders\VC\Auxiliary\Build\vcvars64.bat"
if not exist "%VCVARS_PATH%" (
    echo Error: Could not find vcvars64.bat at %VCVARS_PATH%
    exit /b 1
)
call "%VCVARS_PATH%"
cd /d "C:\Users\a1\Documents\myprojects\llama.cpp"
cmake --build build --config Release --parallel 8
