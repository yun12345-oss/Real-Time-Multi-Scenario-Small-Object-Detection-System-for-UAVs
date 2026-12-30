@echo off
if not exist "D:\本科课程\当代人工智能\实验三\实验三\.venv-gpu\Scripts\python.exe" exit /b 0
if not exist "%CD%\..\.work\v3\trt\tensorrt_bindings" exit /b 0
set "LINGKAN_PYTHON=D:\本科课程\当代人工智能\实验三\实验三\.venv-gpu\Scripts\python.exe"
set "PYTHONPATH=%CD%\..\.work;%CD%\..\.work\libs;%CD%\..\.work\v3\trt"
set "LINGKAN_TRT=1"
exit /b 0
