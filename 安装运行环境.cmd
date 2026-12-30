@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"
set "PYTHONUTF8=1"
set "PYTHONDONTWRITEBYTECODE=1"
echo 此操作需要联网和数 GB 可用空间。请先阅读“先读我.txt”。离线复核无需安装这些依赖。
echo 如仅运行 CPU 兼容演示，请用“安装运行环境.cmd cpu”。
if not defined LINGKAN_QUIET pause
if exist ".venv\Scripts\python.exe" goto packages
py -3.11 -m venv .venv || goto failed
:packages
set "P=.venv\Scripts\python.exe"
set "INDEX=cu124"
if /i "%~1"=="cpu" set "INDEX=cpu"
"%P%" -m pip install --no-cache-dir torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/%INDEX% || goto failed
"%P%" -m pip install --no-cache-dir -r "02_项目代码\运行依赖.txt" || goto failed
if /i "%~1"=="cpu" goto ok
"%P%" -m pip install --no-cache-dir --no-deps --extra-index-url https://pypi.nvidia.com tensorrt-cu12-libs==10.9.0.34 tensorrt-cu12-bindings==10.9.0.34 || goto failed
:ok
echo 依赖安装完成。请运行“检查运行环境.cmd”。
if not defined LINGKAN_QUIET pause
exit /b 0
:failed
echo 安装失败。请检查 Python 3.11 64 位、网络和磁盘空间。
if not defined LINGKAN_QUIET pause
exit /b 1
