@echo off
REM Coverage script for Windows (Issue #13)
REM Run test coverage and generate reports

echo ========================================
echo Running Test Coverage (Issue #13)
echo ========================================
echo.

REM Activate virtual environment if it exists
if exist "venv\Scripts\activate.bat" (
    call venv\Scripts\activate.bat
)

REM Run pytest with coverage
echo Running tests with coverage...
python -m pytest --cov=src --cov-report=html --cov-report=term-missing --cov-report=term

echo.
echo ========================================
echo Coverage Report Generated!
echo ========================================
echo.
echo HTML Report: htmlcov\index.html
echo.
echo To view the HTML report, open htmlcov\index.html in your browser.
echo.

pause

