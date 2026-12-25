@echo off
setlocal
pushd "%~dp0" || exit /b 1
set "studio=out\windows-gpu\flife-studio.exe"
if not exist "%studio%" (
    echo Windows Studio has not been built. See Windows in README.md.
    popd
    pause
    exit /b 1
)
if "%~1"=="" (
    "%studio%" presets\reference-small-world.toml --width 960 --height 640 --look sphere --color lineage-energy --cpu-workers 11 --preparation-threads 5 --controllers gpu
) else (
    "%studio%" %*
)
set "result=%errorlevel%"
popd
if not "%result%"=="0" pause
exit /b %result%
