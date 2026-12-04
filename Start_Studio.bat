@echo off
chcp 65001 >nul
title Lightweight Multimodal Studio (Offline & Wi-Fi LAN)
echo ============================================================
echo   Lightweight Multimodal Studio - Khoi Chay Nhanh
echo ============================================================
echo   [1] Mo tren may tinh nay (100%% Ngoai tuyen - Mac dinh)
echo   [2] Mo qua Wi-Fi Gia Dinh (Dung tren dien thoai Android/iOS)
echo ============================================================
echo.
set "CHOICE=1"
set /p "CHOICE=Chon che do (1 hoac 2, bam Enter de chon 1): "

if "%CHOICE%"=="2" goto LAN_MODE

:LOCAL_MODE
echo.
echo Dang khoi chay che do Ngoai tuyen tren may tinh...
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\run_studio.ps1"
if %ERRORLEVEL% NEQ 0 (
    echo.
    echo [LOI] Khong the khoi chay Studio (ma loi: %ERRORLEVEL%).
    echo Vui long xem huong dan trong docs_vi\00_BAT_DAU_TU_CON_SO_0.md
    pause
)
exit /b %ERRORLEVEL%

:LAN_MODE
echo.
echo ============================================================
echo   Che do Wi-Fi Gia Dinh (LAN) - Mo tren dien thoai cung Wi-Fi:
for /f "tokens=2 delims=:" %%a in ('ipconfig ^| findstr /C:"IPv4"') do (
    for /f "tokens=1" %%b in ("%%a") do (
        echo     http://%%b:8765/
    )
)
echo   (Tren Chrome/Safari: bam Chia se -^> Them vao Man hinh chinh)
echo   Nhan Ctrl+C de tat.
echo ============================================================
echo.
cd /d "%~dp0"
".venv\Scripts\python.exe" -m studio.cli serve --lan --port 8765 --no-open
pause
