@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"
set "PYTHONUTF8=1"
set "PYTHONDONTWRITEBYTECODE=1"
call "02_项目代码\选择环境.cmd"
if defined LINGKAN_PYTHON goto selected
py -3.11 -B "启动凌瞰.py" 本地视频 %*
goto finished
:selected
"%LINGKAN_PYTHON%" -B "启动凌瞰.py" 本地视频 %*
:finished
set "rc=%errorlevel%"
if not "%rc%"=="0" echo 运行异常，请打开 先读我.txt 查看环境和使用说明。
if not "%rc%"=="0" if not defined LINGKAN_QUIET pause
exit /b %rc%
