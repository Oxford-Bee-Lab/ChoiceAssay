:: Run all static analysis checks.
@echo off
cls
call .venv\Scripts\activate.bat
ruff format --exclude "*.ipynb" src test
ruff check --fix --exclude "*.ipynb" src test
ty check
mypy

:: python -m pytest test/ -v
echo.
