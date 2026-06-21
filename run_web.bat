
@echo off
chcp 65001 >nul
echo.
echo ========================================
echo    AI 记忆系统 - Web 界面启动
echo ========================================
echo.

cd /d "%~dp0"

REM 激活虚拟环境
if exist ".venv\Scripts\activate.bat" (
    call .venv\Scripts\activate.bat
    echo [OK] 虚拟环境已激活
) else (
    echo [WARN] 未找到虚拟环境，使用系统 Python
)

REM 检查依赖
python -c "import fastapi" 2>nul
if errorlevel 1 (
    echo [INFO] 正在安装依赖...
    pip install -r requirements.txt
)

REM 设置离线模式，避免 HuggingFace 连接超时
set HF_HUB_OFFLINE=1
set TRANSFORMERS_OFFLINE=1
set HF_DATASETS_OFFLINE=1

REM 启动 Web 服务
echo [INFO] 正在启动 Web 服务...
echo.
echo    地址: http://localhost:8080
echo    API:  http://localhost:8080/docs
echo.
echo    按 Ctrl+C 停止服务
echo.

python -m src.web.app
