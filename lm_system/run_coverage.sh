#!/bin/bash
# Coverage script for Linux/Mac (Issue #13)
# Run test coverage and generate reports

echo "========================================"
echo "Running Test Coverage (Issue #13)"
echo "========================================"
echo ""

# Activate virtual environment if it exists
if [ -f "venv/bin/activate" ]; then
    source venv/bin/activate
fi

# Run pytest with coverage
echo "Running tests with coverage..."
python -m pytest --cov=src --cov-report=html --cov-report=term-missing --cov-report=term

echo ""
echo "========================================"
echo "Coverage Report Generated!"
echo "========================================"
echo ""
echo "HTML Report: htmlcov/index.html"
echo ""
echo "To view the HTML report, open htmlcov/index.html in your browser."
echo ""

