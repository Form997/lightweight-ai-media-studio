@echo off
chcp 65001 >nul
title Lightweight Multimodal Studio (Offline)
echo ============================================================
echo   Lightweight Multimodal Studio - Khoi chay Ngoai tuyen
echo ============================================================
echo.
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\run_studio.ps1"
if %ERRORLEVEL% NEQ 0 (
    echo.
    echo [LOI] Khong the khoi chay Studio (ma loi: %ERRORLEVEL%).
    echo Vui long xem huong dan trong docs_vi\00_BAT_DAU_TU_CON_SO_0.md
    pause
)
